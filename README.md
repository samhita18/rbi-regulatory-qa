# RBI Regulatory Q&A

[![CI](https://github.com/samhita18/rbi-regulatory-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/samhita18/rbi-regulatory-qa/actions/workflows/ci.yml)

Ask a question about the Reserve Bank of India's Master Directions and get an answer that quotes the exact
paragraph it comes from. If the directions don't answer the question, the system says so instead of guessing.

![Demo: an answer with its quote, the passages searched, a refused question and the test results](docs/demo.webp)

*Recorded on a laptop and trimmed ([video](docs/demo.mp4)). The first answer had already been asked once, so it comes from
the app's saved answers; the refusal is live.*

## How it works
1. **Ingest:** `scripts/fetch_rbi.py` downloads the 368 Master Directions from rbi.org.in;
   `src/ingest.py` splits them into ~20,000 sections that follow the documents' own paragraph numbering.
2. **Retrieve:** hybrid search, BM25 keyword search plus `bge-small-en-v1.5` embeddings, fused with Reciprocal Rank Fusion.
3. **Answer:** an LLM (Groq, `gpt-oss-120b`) answers only from the retrieved passages and must quote each one it cites.
4. **Verify and abstain:** every quote is checked against the source text (fuzzy matching is allowed for wording,
   never for numbers). With no verified citation, or a question outside the corpus, it abstains.
5. **Serve:** FastAPI + a React front end, query logging and a metrics endpoint, Docker.

## Results
Evaluation set: 169 answerable questions generated from passages and reviewed by hand (28 dropped), plus
50 questions the directions do not answer (e.g. income tax, SEBI rules). Split into dev (thresholds) and test
(reported below). Answers were graded against reference answers by a separate LLM judge (`gpt-oss-20b`).

**End to end, test split (85 answerable + 25 out-of-scope questions):**

| Metric | Result |
|---|---|
| Answerable questions it answered | 94.1% (80 / 85) |
| Correct when it answered | 93.8% (75 / 80; 1 partial, 4 wrong) |
| Cites the paragraph the answer came from | 92.5% |
| Out-of-scope questions it refused | **100% (25 / 25), 0 made-up answers** |
| Quotes rejected by the verifier | 0.8% |
| Latency (median / 95th pct) | 14.3 s / 22.4 s |

**Retrieval, all 169 answerable questions** (right paragraph, or an identical one, found):

| Search | Top 1 | Top 6 | Top 10 |
|---|---|---|---|
| BM25 | 72.8% | 89.9% | 92.3% |
| Embeddings | 65.7% | 87.6% | 89.9% |
| **Hybrid** | **75.1%** | **91.1%** | **95.3%** |

**Where the 14 seconds go.** The system itself needs about 1 second: 0.12 s to search and 0.88 s for the model
(medians over all 219 questions). The rest, about 13 s, is mostly waiting for Groq's free-tier rate limit between
questions, plus occasional failed calls. A paid key would remove that wait; I have not measured it.

**What I learned**
- An extra retrieval-confidence gate (threshold tuned on dev) did not help on test: coverage fell to 90.6% with
  no gain in accuracy (93.5%), so the shipped system relies on the LLM's answerability check plus quote verification.
- Early on, the quote verifier rejected correct quotes containing "…" and accepted a changed number ("180" vs "90").
  It now checks each quoted piece separately and requires every number to appear exactly in the source.

**Limits:** small test set (25 out-of-scope questions, so the 100% refusal rate has a wide uncertainty);
questions were generated from passages, which favours keyword search; free-tier daily limits meant 35 of 219
answers came from the fallback model (`qwen3.8-27b`), 4 of them in the graded test answers (3 correct, 1 partial).
Full numbers: `eval/results/end_to_end.json`, `eval/results/retrieval.json`.

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env            # add your Groq API key
python scripts/fetch_rbi.py     # ~10 min, polite rate
python src/ingest.py && python src/index.py
uvicorn app.main:app --port 7860      # http://localhost:7860

# reproduce the evaluation (cached, resumable)
python src/evaluate.py split retrieval answers judge score
```

The React source is in `web/`, and its build is already in `app/static`, so Node is only needed to change it:
`cd web && npm install && npm run build`.

Tests: `python -m pytest -q`. They use a tiny made-up set of directions and a fake model, so they need no download or key.

## Data
The RBI documents are not included in this repository. They are downloaded from rbi.org.in by the script above.
Answers link back to the original direction. Not legal advice.
