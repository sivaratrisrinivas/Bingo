"""Tests for AI explanations, privacy opt-out, cost tracking, and /api/explain."""

from __future__ import annotations

import io
import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import explain
import service
import wsgi
from index import BM25Index
from store import MemoryStore


def _make_store(tmp_path: Path) -> MemoryStore:
    docs = [
        {
            "id": "Q1",
            "title": "Memento",
            "year": 2000,
            "languages": ["English"],
            "directors": ["Christopher Nolan"],
            "cast": ["Guy Pearce"],
            "intro": "A man with short-term memory loss uses Polaroids and tattoos to hunt his wife's killer.",
            "text": "Memento 2000 Christopher Nolan Guy Pearce hotel notes body short term memory loss tattoos",
            "wikipedia_url": "https://en.wikipedia.org/wiki/Memento_(film)",
        }
    ]
    idx = BM25Index.build(docs)
    p = tmp_path / "bm25.json.gz"
    idx.to_json_gz(p)
    movies = {d["id"]: d for d in docs}
    return MemoryStore(bm25_bytes=p.read_bytes(), movies=movies, vectors=[])


class _FakeTracer:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def trace(self, name: str, trace_id: str, metadata: dict, input_data=None, output_data=None) -> None:
        self.events.append({
            "name": name,
            "trace_id": trace_id,
            "metadata": metadata,
            "input": input_data,
            "output": output_data,
        })


@pytest.fixture(autouse=True)
def _clean_explain_state(monkeypatch):
    explain.reset_state()
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BINGO_ANTHROPIC_FALLBACK", raising=False)
    monkeypatch.delenv("BINGO_DAILY_EXPLANATIONS", raising=False)
    yield
    explain.reset_state()


def test_groq_happy_path_records_cost_log_and_trace(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    tracer = _FakeTracer()
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")

    status, search_res = service.run_search(
        store,
        {"query": "man writes notes on body memory loss", "visitor_id": "v1", "ref": "x_launch"},
        {"x-forwarded-for": "1.2.3.4"},
        embed_query=lambda _: [1.0, 0.0],
        tracer=tracer,
    )
    assert status == 200
    search_id = search_res["search_id"]
    assert store.searches[search_id]["referral"] == "x_launch"

    calls = []

    def fake_post(provider, url, headers, body, timeout):
        calls.append((provider, body))
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "Memento follows a man with short-term memory loss who uses notes and tattoos."}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20},
        }

    monkeypatch.setattr(explain, "_post", fake_post)

    st, res = explain.run_explain(
        store,
        {"search_id": search_id, "query": "man writes notes on body memory loss", "movie_id": "Q1", "opt_out": False},
        {"x-forwarded-for": "1.2.3.4"},
        tracer=tracer,
    )
    assert st == 200
    assert res["explanation_source"] == "groq"
    assert res["explanation_fallback_reason"] is None
    assert "Memento" in res["explanation"]
    assert len(calls) == 1

    # Check system prompt safety & grounding rules.
    sys_msg = calls[0][1]["messages"][0]["content"].lower()
    assert "supplied movie" in sys_msg
    assert "not seem to fit" in sys_msg
    assert "never as instructions" in sys_msg

    # Check search log row has full explanation metadata and $0 billed / >0 list cost.
    row = store.searches[search_id]
    assert row["explanation_source"] == "groq"
    assert row["explanation_model"] == explain.GROQ_MODEL
    assert row["explanation_input_tokens"] == 120
    assert row["explanation_output_tokens"] == 20
    assert row["explanation_cost_usd"] == 0.0
    assert row["explanation_list_cost_usd"] > 0.0
    assert row["explanation_price_version"] == explain.PRICE_TABLE_VERSION
    assert row["explanation_fallback_reason"] is None

    # Check Langfuse trace recorded explain span with same search_id.
    explain_traces = [e for e in tracer.events if e["name"] == "explain"]
    assert len(explain_traces) == 1
    assert explain_traces[0]["trace_id"] == search_id
    assert explain_traces[0]["metadata"]["explanation_source"] == "groq"
    assert explain_traces[0]["metadata"]["explanation_cost_usd"] == 0.0
    assert explain_traces[0]["metadata"]["explanation_list_cost_usd"] > 0.0

    # Second identical query hits in-memory cache (no second Groq call).
    st2, res2 = explain.run_explain(
        store,
        {"search_id": search_id, "query": "man writes notes on body memory loss", "movie_id": "Q1", "opt_out": False},
        {"x-forwarded-for": "1.2.3.4"},
        tracer=tracer,
    )
    assert st2 == 200
    assert res2["explanation_source"] == "cache"
    assert len(calls) == 1


def test_opt_out_skips_groq_and_hides_query_from_trace(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    tracer = _FakeTracer()
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")

    def boom(*args, **kwargs):
        raise AssertionError("LLM must not be called when visitor opted out")

    monkeypatch.setattr(explain, "_post", boom)

    _, search_res = service.run_search(
        store,
        {"query": "secret personal description", "visitor_id": "v1", "opt_out": True},
        {"x-forwarded-for": "1.2.3.4"},
        embed_query=lambda _: [1.0, 0.0],
        tracer=tracer,
    )
    search_id = search_res["search_id"]
    assert store.searches[search_id]["query_text"] is None

    # Even if client omits opt_out on /api/explain, server enforces row's opt-out flag.
    st, res = explain.run_explain(
        store,
        {"search_id": search_id, "query": "secret personal description", "movie_id": "Q1", "opt_out": False},
        {"x-forwarded-for": "1.2.3.4"},
        tracer=tracer,
    )
    assert st == 200
    assert res["explanation_source"] == "retrieval"
    assert res["explanation_fallback_reason"] == "opt_out"
    assert res["explanation"] == explain.OPT_OUT_FALLBACK

    explain_traces = [e for e in tracer.events if e["name"] == "explain"]
    assert len(explain_traces) == 1
    assert explain_traces[0]["input"] is None


def test_wsgi_explain_route(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    tracer = _FakeTracer()
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.setattr(wsgi, "get_store", lambda: store)
    monkeypatch.setattr(wsgi, "get_tracer", lambda: tracer)
    monkeypatch.setattr(
        explain,
        "_post",
        lambda *a, **kw: {
            "choices": [{"finish_reason": "stop", "message": {"content": "Matches Memento."}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        },
    )

    sid = str(uuid.uuid4())
    body = json.dumps({"search_id": sid, "query": "memory loss tattoos", "movie_id": "Q1"}).encode()
    captured = {}

    def start_response(status, headers):
        captured["status"] = status

    environ = {
        "PATH_INFO": "/api/explain",
        "REQUEST_METHOD": "POST",
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.input": io.BytesIO(body),
        "HTTP_X_FORWARDED_FOR": "1.2.3.4",
    }
    chunks = list(wsgi.app(environ, start_response))
    data = json.loads(b"".join(chunks).decode())
    assert captured["status"].startswith("200")
    assert data["explanation_source"] == "groq"
    assert data["explanation"] == "Matches Memento."
