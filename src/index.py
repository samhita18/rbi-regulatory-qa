"""Build the search indexes over data/processed/chunks.jsonl.

  * BM25 (keyword)      -> data/index/bm25.pkl
  * Dense embeddings    -> data/index/embeddings.npy  (BAAI/bge-small-en-v1.5, 384-d, normalised)

Both are rebuilt from scratch; on CPU the embedding step takes ~10 minutes for ~20k chunks.
"""
import json
import pickle
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
IDX = ROOT / "data" / "index"
EMB_MODEL = "BAAI/bge-small-en-v1.5"

STOP = set("a an and are as at be by for from has have in is it its of on or shall that the their this to was were which will with any such may under".split())


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower()) if t not in STOP]


def chunk_for_index(c):
    """Text that gets indexed: document title + section label + body, so title words help retrieval."""
    return f"{c['title']}. {c['section']}. {c['text']}"


def load_chunks():
    return [json.loads(l) for l in open(CHUNKS, encoding="utf-8")]


def main():
    IDX.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    texts = [chunk_for_index(c) for c in chunks]

    t = time.time()
    bm25 = BM25Okapi([tokenize(x) for x in texts])
    with open(IDX / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 over {len(texts)} chunks in {time.time() - t:.0f}s", flush=True)

    from sentence_transformers import SentenceTransformer
    t = time.time()
    model = SentenceTransformer(EMB_MODEL, device="cpu")
    model.max_seq_length = 384
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True,
                       convert_to_numpy=True).astype(np.float32)
    np.save(IDX / "embeddings.npy", emb)
    (IDX / "meta.json").write_text(json.dumps({"model": EMB_MODEL, "n": len(texts), "dim": int(emb.shape[1])}))
    print(f"embeddings {emb.shape} in {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
