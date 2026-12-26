"""Hybrid retrieval: BM25 keyword search + dense embeddings, fused with Reciprocal Rank Fusion (RRF).
Dense search is optional (used when data/index/embeddings.npy exists)."""
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from index import EMB_MODEL, IDX, load_chunks, tokenize  # noqa: E402

RRF_K = 60


class Retriever:
    def __init__(self, use_dense=True):
        self.chunks = load_chunks()
        with open(IDX / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        self.emb = None
        if use_dense and (IDX / "embeddings.npy").exists():
            from sentence_transformers import SentenceTransformer
            self.emb = np.load(IDX / "embeddings.npy")
            self.model = SentenceTransformer(EMB_MODEL, device="cpu")

    def bm25_scores(self, q):
        return np.asarray(self.bm25.get_scores(tokenize(q)), dtype=np.float32)

    def dense_scores(self, q):
        # bge models expect this instruction prefix on queries (not on passages)
        v = self.model.encode(["Represent this sentence for searching relevant passages: " + q],
                              normalize_embeddings=True)[0]
        return self.emb @ v

    def search(self, q, k=8, mode="hybrid", pool=100):
        """Return list of (chunk_index, fused_score, details)."""
        res = {}
        lists = []
        if mode in ("bm25", "hybrid"):
            s = self.bm25_scores(q)
            lists.append(("bm25", s))
        if mode in ("dense", "hybrid") and self.emb is not None:
            lists.append(("dense", self.dense_scores(q)))
        for name, s in lists:
            top = np.argpartition(-s, pool)[:pool] if len(s) > pool else np.arange(len(s))
            top = top[np.argsort(-s[top])]
            for rank, i in enumerate(top):
                d = res.setdefault(int(i), {"rrf": 0.0})
                d["rrf"] += 1.0 / (RRF_K + rank + 1)
                d[f"{name}_rank"] = rank + 1
                d[f"{name}_score"] = float(s[i])
        order = sorted(res.items(), key=lambda kv: -kv[1]["rrf"])[:k]
        return [(i, d["rrf"], d) for i, d in order]
