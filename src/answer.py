"""Answer a question from retrieved RBI passages, with checked citations and abstention.

Pipeline
  1. retrieve top-k chunks (hybrid BM25 + dense)
  2. LLM answers ONLY from those chunks; every claim must cite a chunk number and copy a
     short supporting quote from it; it may say the passages don't answer the question
  3. verify: each quote must really appear in the cited chunk (fuzzy match). Unverified
     citations are dropped.
  4. abstain unless (a) the LLM says it is answerable, (b) at least one citation verifies,
     and (c) the retrieval-confidence score clears a threshold calibrated on the dev set.
"""
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from llm import chat_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "data" / "gate.json"   # written by evaluate.py (threshold calibrated on dev)
TOP_K = 6

SYSTEM = """You answer questions about Reserve Bank of India (RBI) Master Directions using ONLY the numbered passages given.
Rules:
- Use only facts stated in the passages. Never use outside knowledge.
- If the passages do not clearly answer the question, set "answerable" to false and leave "answer" empty.
- Every sentence of the answer must end with citation markers like [2] that point to the passage(s) supporting it.
- For each passage you cite, copy one short exact quote (5-30 words) from that passage that supports your answer.
- If passages for different entity types (e.g. commercial banks vs co-operative banks) disagree, answer for the entity the question asks about and say which entity the rule is for.
- Be concise: at most 5 sentences.
Return JSON: {"answerable": true/false, "answer": "...", "citations": [{"passage": <number>, "quote": "..."}]}"""


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%.]", " ", s.lower())).strip()


def quote_found(quote, text, min_ratio=0.85):
    """True if `quote` appears in `text`. Quotes shortened with "..." are checked piece by piece:
    every piece of 3+ words must appear (exactly after normalisation, or as a close fuzzy match)."""
    pieces = [p for p in re.split(r"\.\.\.+|\u2026", quote) if len(norm(p).split()) >= 3]
    if len(pieces) > 1:
        return all(_piece_found(p, text, min_ratio) for p in pieces)
    return _piece_found(quote, text, min_ratio)


def _piece_found(quote, text, min_ratio):
    q, t = norm(quote), norm(text)
    if not q or len(q.split()) < 3:
        return False
    if q in t:
        return True
    # fuzzy matching tolerates wording slips, never changed numbers ("180 days" vs "90 days")
    if not set(re.findall(r"\d+(?:\.\d+)?", q)) <= set(re.findall(r"\d+(?:\.\d+)?", t)):
        return False
    n = len(q)
    best = 0.0
    step = max(1, n // 4)
    for i in range(0, max(1, len(t) - n + 1), step):
        r = SequenceMatcher(None, q, t[i:i + n]).ratio()
        best = max(best, r)
        if best >= min_ratio:
            return True
    return False


def retrieval_confidence(hits):
    """Features of the retrieval result that indicate whether the corpus covers the question."""
    top = hits[0][2] if hits else {}
    return {
        "dense_top": float(top.get("dense_score", 0.0)),
        "bm25_top": float(top.get("bm25_score", 0.0)),
        "agree": 1.0 if top.get("dense_rank") and top.get("bm25_rank") else 0.0,
    }


def load_gate():
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    return {"dense_min": 0.0}


def answer(question, retriever, k=TOP_K, gate=None, models=None):
    t0 = time.time()
    gate = gate or load_gate()
    hits = retriever.search(question, k=k)
    t_ret = time.time() - t0
    passages = []
    for n, (i, score, d) in enumerate(hits, 1):
        c = retriever.chunks[i]
        passages.append(f"[{n}] {c['title']} | {c['section']}\n{c['text']}")
    user = "Passages:\n\n" + "\n\n".join(passages) + f"\n\nQuestion: {question}"
    llm = chat_json([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    models=models, max_tokens=900)
    j = llm["json"] or {}

    verified, rejected = [], []
    for cit in j.get("citations", []) or []:
        try:
            n = int(cit.get("passage"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= len(hits):
            continue
        c = retriever.chunks[hits[n - 1][0]]
        item = {"passage": n, "quote": cit.get("quote", ""), "chunk_id": c["chunk_id"], "title": c["title"],
                "section": c["section"], "url": c["url"], "ref_no": c["ref_no"], "date": c["date"]}
        (verified if quote_found(item["quote"], c["text"]) else rejected).append(item)

    conf = retrieval_confidence(hits)
    llm_says = bool(j.get("answerable")) and bool((j.get("answer") or "").strip())
    passes_gate = conf["dense_top"] >= gate.get("dense_min", 0.0)
    decision = "answer" if (llm_says and verified and passes_gate) else "abstain"
    reason = ("ok" if decision == "answer" else
              "model found no answer in the passages" if not llm_says else
              "no citation could be verified against the source text" if not verified else
              "question looks outside the RBI Master Directions covered here")
    return {
        "question": question, "decision": decision, "reason": reason,
        "answer": j.get("answer", "") if decision == "answer" else "",
        "citations": verified, "rejected_citations": rejected,
        "retrieved": [{"rank": n, "chunk_id": retriever.chunks[i]["chunk_id"], "title": retriever.chunks[i]["title"],
                       "section": retriever.chunks[i]["section"], "rrf": round(s, 4),
                       **{kk: v for kk, v in d.items() if kk != "rrf"}} for n, (i, s, d) in enumerate(hits, 1)],
        "signals": {**conf, "llm_answerable": llm_says, "n_verified": len(verified), "n_rejected": len(rejected)},
        "model": llm["model"], "latency": {"retrieval_s": round(t_ret, 3), "llm_s": llm["latency_s"],
                                          "total_s": round(time.time() - t0, 3)},
        "tokens": {"prompt": llm["prompt_tokens"], "completion": llm["completion_tokens"]},
    }
