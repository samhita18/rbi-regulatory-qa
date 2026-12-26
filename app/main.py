"""FastAPI service: ask questions about RBI Master Directions, get cited answers or a clear abstention.

  GET  /            web UI
  POST /api/ask     {"question": "..."} -> answer, citations, decision, signals, latency
  GET  /api/metrics live usage stats (from the local SQLite query log)
  GET  /api/evaluation the saved test results
  GET  /health      readiness
"""
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from answer import answer  # noqa: E402
from llm import LLMError  # noqa: E402
from retrieve import Retriever  # noqa: E402

DB = Path(os.environ.get("LOG_DB", ROOT / "data" / "query_log.sqlite"))
log = logging.getLogger("rbi-qa")
RATE_PER_MIN = 6           # per client IP: protects the free LLM quota
CACHE_SIZE = 256

app = FastAPI(title="RBI Regulatory Q&A", version="1.0")
# No retrieval-score threshold: the one tuned on dev did not help on the test questions (see README).
state = {"retriever": None, "gate": {"dense_min": 0.0}}
cache: "OrderedDict[str, dict]" = OrderedDict()
hits_by_ip = defaultdict(list)
lock = threading.Lock()


def db():
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS queries (ts REAL, question TEXT, decision TEXT, reason TEXT,
                   model TEXT, latency_s REAL, prompt_tokens INT, completion_tokens INT, n_citations INT,
                   dense_top REAL, cached INT)""")
    return con


@app.on_event("startup")
def load():
    state["retriever"] = Retriever()
    try:
        db().close()
    except sqlite3.Error as e:
        log.warning("query log unavailable (%s); answering still works", e)


class Ask(BaseModel):
    question: str = Field(min_length=5, max_length=500)


def rate_limited(ip):
    now = time.time()
    with lock:
        hits_by_ip[ip] = [t for t in hits_by_ip[ip] if now - t < 60]
        if len(hits_by_ip[ip]) >= RATE_PER_MIN:
            return True
        hits_by_ip[ip].append(now)
    return False


@app.post("/api/ask")
def ask(body: Ask, request: Request):
    q = " ".join(body.question.split())
    key = q.lower()
    cached = key in cache
    if cached:
        res = cache[key]
        cache.move_to_end(key)
    else:
        if rate_limited(request.client.host if request.client else "?"):
            raise HTTPException(429, "Too many questions in a minute. Please wait a little.")
        try:
            res = answer(q, state["retriever"], gate=state["gate"])
        except LLMError:
            raise HTTPException(503, "The language model is busy (free-tier limit). Please try again shortly.")
        cache[key] = res
        if len(cache) > CACHE_SIZE:
            cache.popitem(last=False)
    try:                      # logging must never break answering
        with db() as con:
            con.execute("INSERT INTO queries VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                        (time.time(), q, res["decision"], res["reason"], res["model"],
                         0.0 if cached else res["latency"]["total_s"], res["tokens"]["prompt"],
                         res["tokens"]["completion"], len(res["citations"]), res["signals"]["dense_top"], int(cached)))
    except sqlite3.Error as e:
        log.warning("could not log query: %s", e)
    return {**res, "cached": cached}


@app.get("/api/metrics")
def metrics():
    try:
        with db() as con:
            rows = con.execute("SELECT decision, latency_s, prompt_tokens, completion_tokens, cached, reason FROM queries").fetchall()
    except sqlite3.Error:
        return {"queries": 0, "note": "query log unavailable"}
    if not rows:
        return {"queries": 0}
    live = [r for r in rows if not r[4]]
    lat = sorted(r[1] for r in live) or [0.0]
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
    reasons = defaultdict(int)
    for r in rows:
        if r[0] == "abstain":
            reasons[r[5]] += 1
    return {"queries": len(rows), "answered": sum(r[0] == "answer" for r in rows),
            "abstained": sum(r[0] == "abstain" for r in rows), "abstain_reasons": reasons,
            "cache_hit_rate": round(sum(r[4] for r in rows) / len(rows), 3),
            "latency_p50_s": round(pct(0.5), 2), "latency_p95_s": round(pct(0.95), 2),
            "tokens_total": sum(r[2] + r[3] for r in live)}


@app.get("/api/evaluation")
def evaluation():
    folder = ROOT / "eval" / "results"
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))  # noqa: E731
    return {"end_to_end": read("end_to_end.json")["test_without_retrieval_gate"], "retrieval": read("retrieval.json")}


@app.get("/health")
def health():
    r = state["retriever"]
    return {"ok": r is not None, "chunks": len(r.chunks) if r else 0, "dense": bool(r and r.emb is not None),
            "gate": state["gate"]}


@app.get("/")
def home():
    return FileResponse(ROOT / "app" / "static" / "index.html")


app.mount("/assets", StaticFiles(directory=ROOT / "app" / "static" / "assets"), name="assets")
