"""Evaluate retrieval, answers, citations and abstention on the held-out question set.

Stages (each cached, safe to re-run):
  python src/evaluate.py split       -> eval/questions.jsonl (reviewed answerable + unanswerable, dev/test split)
  python src/evaluate.py retrieval   -> eval/results/retrieval.json  (BM25 vs dense vs hybrid)
  python src/evaluate.py answers     -> eval/runs/answers.jsonl      (one LLM call per question, cached)
  python src/evaluate.py judge       -> eval/runs/judgements.jsonl   (LLM judge vs reference answer, cached)
  python src/evaluate.py score       -> data/gate.json (threshold from DEV) + eval/results/end_to_end.json (TEST)
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from index import load_chunks, tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "eval"
RUNS, RES = EV / "runs", EV / "results"
for d in (RUNS, RES):
    d.mkdir(parents=True, exist_ok=True)
SEED = 11
DUP_JACCARD = 0.8          # chunks this similar to the gold chunk count as the same evidence


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if Path(path).exists() else []


def write_jl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ split
def split():
    gen = [g for g in jl(EV / "generated_questions.jsonl") if g["usable"] and len(g["question"]) > 20]
    review = {}
    if (EV / "review.json").exists():          # manual review: {"chunk_id": "drop" | "keep"}
        review = json.loads((EV / "review.json").read_text())
    gen = [g for g in gen if review.get(g["chunk_id"], "keep") == "keep"]
    una = [l.strip() for l in open(EV / "unanswerable.txt", encoding="utf-8") if l.strip() and not l.startswith("#")]
    rows = [{"qid": f"a{i:03d}", "type": "answerable", **g} for i, g in enumerate(gen)]
    rows += [{"qid": f"u{i:03d}", "type": "unanswerable", "question": q} for i, q in enumerate(una)]
    rng = random.Random(SEED)
    for t in ("answerable", "unanswerable"):
        group = [r for r in rows if r["type"] == t]
        rng.shuffle(group)
        for j, r in enumerate(group):
            r["split"] = "dev" if j < len(group) // 2 else "test"
    write_jl(EV / "questions.jsonl", rows)
    print({t: {s: sum(r["type"] == t and r["split"] == s for r in rows) for s in ("dev", "test")}
           for t in ("answerable", "unanswerable")})


# ------------------------------------------------------------------ retrieval
def gold_equivalents(chunks):
    """Map chunk_id -> set of chunk indices with near-identical text (same paragraph repeated
    across directions for different entity types)."""
    toks = [set(tokenize(c["text"])) for c in chunks]
    idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    def eq(cid):
        g = toks[idx[cid]]
        return {i for i, t in enumerate(toks) if t and len(g & t) / len(g | t) >= DUP_JACCARD}
    return idx, eq


def retrieval():
    from retrieve import Retriever
    r = Retriever()
    qs = [q for q in jl(EV / "questions.jsonl") if q["type"] == "answerable"]
    idx, eq = gold_equivalents(r.chunks)
    out = {}
    for mode in ("bm25", "dense", "hybrid"):
        ranks = []
        for q in qs:
            golds = eq(q["chunk_id"])
            hits = [i for i, _, _ in r.search(q["question"], k=20, mode=mode)]
            rank = next((n for n, i in enumerate(hits, 1) if i in golds), None)
            ranks.append(rank)
        rk = np.array([x if x else 999 for x in ranks])
        out[mode] = {"n": len(qs), **{f"Hit@{k}": float(np.mean(rk <= k)) for k in (1, 3, 6, 10, 20)},
                     "MRR@20": float(np.mean([1 / x if x else 0 for x in ranks]))}
        print(mode, {k: round(v, 3) for k, v in out[mode].items()})
    (RES / "retrieval.json").write_text(json.dumps(out, indent=2))


# ------------------------------------------------------------------ answers (cached)
def answers():
    from answer import answer
    from retrieve import Retriever
    r = Retriever()
    done = {x["qid"] for x in jl(RUNS / "answers.jsonl")}
    gate_off = {"dense_min": -1.0}           # record raw signals; the gate is applied later in score()
    with open(RUNS / "answers.jsonl", "a", encoding="utf-8") as f:
        for q in jl(EV / "questions.jsonl"):
            if q["qid"] in done:
                continue
            try:
                a = answer(q["question"], r, gate=gate_off)
            except Exception as e:
                print(q["qid"], "error", str(e)[:160])
                if "per day" in str(e):
                    print("Daily LLM quota reached - re-run tomorrow, finished answers are kept.")
                    return
                continue
            f.write(json.dumps({"qid": q["qid"], **a}, ensure_ascii=False) + "\n")
            f.flush()
            print(q["qid"], a["decision"], a["latency"]["total_s"], flush=True)


# ------------------------------------------------------------------ judge (cached)
JUDGE = """Compare a system's answer with a reference answer to a question about RBI regulations.
Question: {question}
Reference answer: {ref}
System answer: {sys}
Grade the system answer:
- "correct": states the reference's key fact(s) without contradicting it (extra accurate detail is fine)
- "partial": some of the key facts but missing or vague on an important one
- "incorrect": contradicts the reference or gives a different rule/number
Return JSON {{"grade": "correct" | "partial" | "incorrect", "why": "<one short sentence>"}}"""


def judge():
    from llm import chat_json
    qs = {q["qid"]: q for q in jl(EV / "questions.jsonl")}
    done = {x["qid"] for x in jl(RUNS / "judgements.jsonl")}
    with open(RUNS / "judgements.jsonl", "a", encoding="utf-8") as f:
        for a in jl(RUNS / "answers.jsonl"):
            q = qs.get(a["qid"])
            if not q or q["type"] != "answerable" or q["split"] != "test" or a["qid"] in done or not a["answer"]:
                continue
            try:
                r = chat_json([{"role": "user", "content": JUDGE.format(question=q["question"], ref=q["answer"],
                                                                     sys=a["answer"])}],
                          models=["openai/gpt-oss-20b", "qwen/qwen3.8-27b"], max_tokens=200)
            except Exception as ex:
                print("judge stopped:", str(ex)[:120])
                return
            f.write(json.dumps({"qid": a["qid"], "grade": r["json"].get("grade"), "why": r["json"].get("why"),
                                "judge": r["model"]}) + "\n")
            f.flush()


# ------------------------------------------------------------------ score
def score():
    chunks = load_chunks()
    idx, eq = gold_equivalents(chunks)
    qs = {q["qid"]: q for q in jl(EV / "questions.jsonl")}
    ans = {a["qid"]: a for a in jl(RUNS / "answers.jsonl")}
    jud = {j["qid"]: j["grade"] for j in jl(RUNS / "judgements.jsonl")}

    # re-verify every cached citation with the current verifier (no LLM calls needed)
    from answer import quote_found
    for a in ans.values():
        allc = a["citations"] + a["rejected_citations"]
        a["citations"] = [c for c in allc if quote_found(c["quote"], chunks[idx[c["chunk_id"]]]["text"])]
        a["rejected_citations"] = [c for c in allc if c not in a["citations"]]
        a["signals"]["n_verified"] = len(a["citations"])

    def base_decision(a):            # LLM says answerable AND >= 1 verified citation
        return a["signals"]["llm_answerable"] and a["signals"]["n_verified"] > 0

    # calibrate the retrieval gate on DEV: highest dense-score threshold that keeps
    # >= 98% of dev answerable questions the model could answer.
    dev = [ans[q] for q in ans if qs[q]["split"] == "dev"]
    dev_ok = sorted(a["signals"]["dense_top"] for a in dev if qs[a["qid"]]["type"] == "answerable" and base_decision(a))
    thr = float(dev_ok[int(0.02 * len(dev_ok))]) if dev_ok else 0.0
    gate = {"dense_min": round(thr, 4), "calibrated_on": "dev", "rule": "keep 98% of answerable dev questions"}
    (ROOT / "data" / "gate.json").write_text(json.dumps(gate, indent=2))

    def report(split_name, use_gate):
        rows = [ans[q] for q in ans if qs[q]["split"] == split_name]
        A = [a for a in rows if qs[a["qid"]]["type"] == "answerable"]
        U = [a for a in rows if qs[a["qid"]]["type"] == "unanswerable"]

        def decides(a):
            return base_decision(a) and (not use_gate or a["signals"]["dense_top"] >= thr)
        answered = [a for a in A if decides(a)]
        grades = [jud.get(a["qid"]) for a in answered]
        cite_gold = []
        for a in answered:
            golds = eq(qs[a["qid"]]["chunk_id"])
            cite_gold.append(any(idx[c["chunk_id"]] in golds for c in a["citations"]))
        lat = [a["latency"]["total_s"] for a in rows]
        toks = [a["tokens"]["prompt"] + a["tokens"]["completion"] for a in rows]
        n_cits = sum(len(a["citations"]) + len(a["rejected_citations"]) for a in rows)
        n_bad = sum(len(a["rejected_citations"]) for a in rows)
        return {
            "n_answerable": len(A), "n_unanswerable": len(U),
            "coverage_answerable": len(answered) / max(1, len(A)),
            "accuracy_when_answered": sum(g == "correct" for g in grades) / max(1, len(answered)),
            "partial_when_answered": sum(g == "partial" for g in grades) / max(1, len(answered)),
            "wrong_when_answered": sum(g == "incorrect" for g in grades) / max(1, len(answered)),
            "cites_gold_evidence": float(np.mean(cite_gold)) if cite_gold else 0.0,
            "correct_abstention_unanswerable": sum(not decides(a) for a in U) / max(1, len(U)),
            "false_answers_on_unanswerable": sum(decides(a) for a in U),
            "citations_rejected_by_verifier": n_bad / max(1, n_cits),
            "latency_p50_s": float(np.percentile(lat, 50)), "latency_p95_s": float(np.percentile(lat, 95)),
            "tokens_per_query_mean": float(np.mean(toks)),
        }

    out = {"gate": gate,
           "test_without_retrieval_gate": report("test", False),
           "test_with_retrieval_gate": report("test", True),
           "dev_with_retrieval_gate": report("dev", True)}
    (RES / "end_to_end.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    stages = {"split": split, "retrieval": retrieval, "answers": answers, "judge": judge, "score": score}
    for name in sys.argv[1:] or ["score"]:
        stages[name]()
