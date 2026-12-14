"""Build the evaluation set.

Answerable questions: sample real chunks (at most one per document, >= 100 words), and ask an LLM
to write one specific question that the passage alone answers, plus a short reference answer.
The gold evidence is the source chunk. Because several RBI directions repeat the same paragraph
for different entity types (e.g. commercial banks vs regional rural banks), the question must
name the entity type, and retrieval counts a hit on any near-identical chunk (see evaluate.py).

Unanswerable questions: written by hand in eval/unanswerable.txt (topics the corpus does not cover).
Generated questions are then filtered (see review step in README) before use.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from index import load_chunks  # noqa: E402
from llm import chat_json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "generated_questions.jsonl"
N = 220
SEED = 7

PROMPT = """You are building a test set for a question-answering system over Reserve Bank of India (RBI) Master Directions.

Document: {title}
Section: {section}
Passage:
\"\"\"{text}\"\"\"

Write ONE question that a bank compliance officer might realistically ask, which this passage alone answers.
Rules:
- Ask about a specific requirement, limit, timeline, condition or definition stated in the passage.
- Name the type of entity the rule applies to (for example "commercial banks", "NBFCs", "payment aggregators") if the passage makes it clear, so the question is unambiguous.
- Do NOT copy the document title, and do not refer to "the passage" or "this document".
- If the passage has no substantive rule (only headings, a table of contents, signatures or repealed-circular lists), set "usable" to false.
Return JSON: {{"usable": true/false, "question": "...", "answer": "short answer using the passage's facts"}}"""


def main():
    random.seed(SEED)
    chunks = load_chunks()
    by_doc = {}
    for c in chunks:
        if c["n_words"] >= 100 and c["section"] != "Preamble":
            by_doc.setdefault(c["doc_id"], []).append(c)
    docs = sorted(by_doc)
    random.shuffle(docs)
    picked = [random.choice(by_doc[d]) for d in docs[:N]]

    done = set()
    if OUT.exists():
        done = {json.loads(l)["chunk_id"] for l in open(OUT, encoding="utf-8")}
    with open(OUT, "a", encoding="utf-8") as f:
        for i, c in enumerate(picked, 1):
            if c["chunk_id"] in done:
                continue
            try:
                r = chat_json([{"role": "user", "content": PROMPT.format(**c)}],
                              models=["openai/gpt-oss-20b", "qwen/qwen3.8-27b"], max_tokens=400)
            except Exception as e:
                print(i, "failed", e)
                continue
            j = r["json"]
            rec = {"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "section": c["section"],
                   "usable": bool(j.get("usable")), "question": j.get("question", ""), "answer": j.get("answer", ""),
                   "generator": r["model"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(picked)}", flush=True)


if __name__ == "__main__":
    main()
