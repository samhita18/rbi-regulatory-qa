# RBI Regulatory Q&A

Ask a question about the Reserve Bank of India's Master Directions and get an answer that quotes the exact
paragraph it comes from. If the directions don't answer the question, the system says so instead of guessing.

> **Status: work in progress.** The pipeline runs end to end; the full evaluation is still running
> (free-tier LLM limits) and final numbers will be added here.

## How it works
1. **Ingest:** `scripts/fetch_rbi.py` downloads the 368 Master Directions from rbi.org.in;
   `src/ingest.py` splits them into ~20,000 sections that follow the documents' own paragraph numbering.
2. **Retrieve:** hybrid search, BM25 keyword search plus `bge-small-en-v1.5` embeddings, fused with Reciprocal Rank Fusion.
3. **Answer:** an LLM (Groq, `gpt-oss-120b`) answers only from the retrieved passages and must quote each one it cites.
4. **Verify and abstain:** every quote is checked against the source text (fuzzy matching is allowed for wording,
   never for numbers). With no verified citation, or a question outside the corpus, it abstains.
5. **Serve:** FastAPI + a small web UI, query logging and a metrics endpoint, Docker.

## Results so far
Retrieval on 169 held-out questions (the right paragraph or an identical one found):

| Search | Top 1 | Top 6 | Top 10 |
|---|---|---|---|
| BM25 | 72.8% | 89.9% | 92.3% |
| Embeddings | 65.7% | 87.6% | 89.9% |
| **Hybrid** | **75.1%** | **91.1%** | **95.3%** |

Caveat: the test questions were generated from passages (then reviewed by hand), which favours keyword search.

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env            # add your Groq API key
python scripts/fetch_rbi.py     # ~10 min, polite rate
python src/ingest.py && python src/index.py
uvicorn app.main:app --port 7860
```

## Data
The RBI documents are not included in this repository. They are downloaded from rbi.org.in by the script above.
Answers link back to the original direction. Not legal advice.
