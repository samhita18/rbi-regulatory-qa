"""The whole service on two made-up directions with a fake model: no download, no key, no network."""
import json
import pickle
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rank_bm25 import BM25Okapi

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("", "src")]
import answer as answer_module  # noqa: E402
import index  # noqa: E402
import retrieve  # noqa: E402
from app import main  # noqa: E402

GOLD = "Gold loan accounts shall be treated as NPAs if instalments remain overdue for more than 90 days."
QUESTION = "When is a gold loan treated as an NPA?"


def chunk(number, title, text):
    return {"chunk_id": f"{number}-1-0", "title": title, "section": "Chapter I", "text": text,
            "url": f"https://www.rbi.org.in/{number}", "ref_no": f"RBI/{number}", "date": "October 01, 2026"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    chunks = [chunk(1, "Gold loan directions", GOLD),
              chunk(2, "Country risk directions", "Country exposure limits shall be reviewed at least once a year."),
              chunk(3, "Outsourcing directions", "The bank shall keep a register of its service providers.")]
    (tmp_path / "chunks.jsonl").write_text("\n".join(map(json.dumps, chunks)), encoding="utf-8")
    bm25 = BM25Okapi([index.tokenize(index.chunk_for_index(c)) for c in chunks])
    (tmp_path / "bm25.pkl").write_bytes(pickle.dumps(bm25))
    monkeypatch.setattr(index, "CHUNKS", tmp_path / "chunks.jsonl")
    monkeypatch.setattr(retrieve, "IDX", tmp_path)
    monkeypatch.setattr(main, "DB", tmp_path / "log.sqlite")
    main.cache.clear()
    main.hits_by_ip.clear()
    with TestClient(main.app) as c:
        yield c


def model_says(monkeypatch, **reply):
    calls = []

    def fake(messages, **kw):
        calls.append(messages)
        return {"json": reply, "model": "fake", "latency_s": 0.1, "prompt_tokens": 10, "completion_tokens": 5}

    monkeypatch.setattr(answer_module, "chat_json", fake)
    return calls


def ask(client, question=QUESTION):
    return client.post("/api/ask", json={"question": question})


def test_answer_with_a_real_quote_is_returned_with_its_source(client, monkeypatch):
    calls = model_says(monkeypatch, answerable=True, answer="After more than 90 days [1].",
                       citations=[{"passage": 1, "quote": "instalments remain overdue for more than 90 days"}])
    r = ask(client).json()
    assert r["decision"] == "answer"
    assert r["citations"][0]["url"] == "https://www.rbi.org.in/1"
    assert GOLD in calls[0][1]["content"]           # the model was given the right passage


def test_answer_with_an_invented_quote_is_refused(client, monkeypatch):
    model_says(monkeypatch, answerable=True, answer="After 180 days [1].",
               citations=[{"passage": 1, "quote": "instalments remain overdue for more than 180 days"}])
    r = ask(client).json()
    assert (r["decision"], r["answer"], r["citations"]) == ("abstain", "", [])


def test_citation_of_a_passage_that_was_not_given_is_ignored(client, monkeypatch):
    model_says(monkeypatch, answerable=True, answer="Yes [9].", citations=[{"passage": 9, "quote": GOLD}])
    assert ask(client).json()["decision"] == "abstain"


def test_low_retrieval_score_is_refused_even_with_a_valid_quote(client, monkeypatch):
    model_says(monkeypatch, answerable=True, answer="After 90 days [1].", citations=[{"passage": 1, "quote": GOLD}])
    monkeypatch.setitem(main.state, "gate", {"dense_min": 0.5})
    assert ask(client).json()["decision"] == "abstain"


def test_same_question_again_does_not_call_the_model(client, monkeypatch):
    calls = model_says(monkeypatch, answerable=False, answer="", citations=[])
    assert ask(client).json()["cached"] is False
    assert ask(client, QUESTION.upper()).json()["cached"] is True
    assert len(calls) == 1
    m = client.get("/api/metrics").json()
    assert (m["queries"], m["abstained"], m["cache_hit_rate"]) == (2, 2, 0.5)


def test_too_many_questions_in_a_minute_are_stopped(client, monkeypatch):
    model_says(monkeypatch, answerable=False, answer="", citations=[])
    codes = [ask(client, f"Question number {i}?").status_code for i in range(main.RATE_PER_MIN + 1)]
    assert codes == [200] * main.RATE_PER_MIN + [429]


def test_model_failure_gives_a_clear_503(client, monkeypatch):
    def down(*a, **k):
        raise main.LLMError("no quota")
    monkeypatch.setattr(answer_module, "chat_json", down)
    assert ask(client).status_code == 503


def test_page_and_saved_results_are_served(client):
    page = client.get("/").text
    script = page.split('src="')[1].split('"')[0]
    assert client.get(script).status_code == 200
    assert client.get("/api/evaluation").json()["end_to_end"]["n_answerable"] == 85
    assert client.get("/health").json()["chunks"] == 3
    assert ask(client, "hi").status_code == 422
