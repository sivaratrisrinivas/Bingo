"""Automated mocked kill tests for every external dependency and budget guard."""

from __future__ import annotations

import io
import logging
import sys
import urllib.error
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import explain
import service
import tracing
from index import BM25Index
from store import MemoryStore, PostgresStore


def _make_store(tmp_path: Path) -> MemoryStore:
    docs = [
        {
            "id": "Q1",
            "title": "Memento",
            "year": 2000,
            "languages": ["English"],
            "directors": ["Christopher Nolan"],
            "cast": ["Guy Pearce"],
            "intro": "A man with short-term memory loss uses notes and tattoos.",
            "text": "Memento 2000 Christopher Nolan Guy Pearce hotel notes body short term memory loss",
            "wikipedia_url": "https://en.wikipedia.org/wiki/Memento_(film)",
        }
    ]
    idx = BM25Index.build(docs)
    p = tmp_path / "bm25.json.gz"
    idx.to_json_gz(p)
    return MemoryStore(bm25_bytes=p.read_bytes(), movies={d["id"]: d for d in docs}, vectors=[])


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    explain.reset_state()
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BINGO_ANTHROPIC_FALLBACK", raising=False)
    monkeypatch.delenv("BINGO_DAILY_EXPLANATIONS", raising=False)
    monkeypatch.delenv("BINGO_DB_WRITE_LIMIT_BYTES", raising=False)
    yield
    explain.reset_state()


def test_kill_groq_down_429_timeout_and_circuit_breaker(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret")
    movie = store.movie_rows["Q1"]

    # 1. Connection error
    monkeypatch.setattr(explain, "_post", lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("down")))
    r1 = explain.explain(store, {"query": "q1"}, movie)
    assert r1["explanation_source"] == "retrieval"
    assert r1["explanation"] == explain.FALLBACK
    assert r1["explanation_fallback_reason"] == "groq_urlerror"

    # 2. HTTP 429
    def err_429(*a, **k):
        raise urllib.error.HTTPError(explain.GROQ_URL, 429, "Too Many Requests", {}, io.BytesIO(b""))

    monkeypatch.setattr(explain, "_post", err_429)
    r2 = explain.explain(store, {"query": "q2"}, movie)
    assert r2["explanation_source"] == "retrieval"
    assert r2["explanation_fallback_reason"] == "groq_http_429"

    # 3. Timeout -> hits threshold (3) and opens circuit breaker
    monkeypatch.setattr(explain, "_post", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")))
    r3 = explain.explain(store, {"query": "q3"}, movie)
    assert r3["explanation_source"] == "retrieval"
    assert r3["explanation_fallback_reason"] == "groq_circuit_open"

    # 4. Next call skips Groq entirely while circuit is open
    called = []
    monkeypatch.setattr(explain, "_post", lambda *a, **k: called.append(1))
    r4 = explain.explain(store, {"query": "q4"}, movie)
    assert r4["explanation_source"] == "retrieval"
    assert r4["explanation_fallback_reason"] == "groq_circuit_open"
    assert called == []


def test_kill_anthropic_off_by_default_and_400_cooldown(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    movie = store.movie_rows["Q1"]
    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    # BINGO_ANTHROPIC_FALLBACK is NOT set -> Anthropic must never be called.

    providers = []

    def fail_all(provider, *a, **k):
        providers.append(provider)
        raise urllib.error.HTTPError(explain.GROQ_URL, 503, "Service Unavailable", {}, io.BytesIO(b""))

    monkeypatch.setattr(explain, "_post", fail_all)
    r1 = explain.explain(store, {"query": "q1"}, movie)
    assert providers == ["groq"]
    assert r1["explanation_source"] == "retrieval"

    # Enable Anthropic fallback; HTTP 400 (no credit) falls back immediately and triggers cooldown.
    explain.reset_state()
    monkeypatch.setenv("BINGO_ANTHROPIC_FALLBACK", "1")
    providers.clear()

    def fail_groq_and_anthropic_400(provider, *a, **k):
        providers.append(provider)
        if provider == "anthropic":
            explain._block_anthropic()
            raise urllib.error.HTTPError(explain.ANTHROPIC_URL, 400, "Bad Request", {}, io.BytesIO(b""))
        raise urllib.error.HTTPError(explain.GROQ_URL, 429, "Too Many Requests", {}, io.BytesIO(b""))

    monkeypatch.setattr(explain, "_post", fail_groq_and_anthropic_400)
    r2 = explain.explain(store, {"query": "q2"}, movie)
    assert providers == ["groq", "anthropic"]
    assert r2["explanation_source"] == "retrieval"
    assert r2["explanation_fallback_reason"] == "anthropic_http_400"

    # Next call skips Groq because the 429 opened its circuit, and skips Anthropic during its cooldown.
    providers.clear()
    r3 = explain.explain(store, {"query": "q3"}, movie)
    assert providers == []
    assert r3["explanation_source"] == "retrieval"
    assert r3["explanation_fallback_reason"] == "groq_circuit_open"


def test_kill_embeddings_down_falls_back_to_bm25_and_logs_warning(tmp_path, monkeypatch, caplog):
    store = _make_store(tmp_path)
    secret_token = "cf-super-secret-token-xyz"

    def fail_embed(_text: str):
        raise urllib.error.HTTPError(
            f"https://api.cloudflare.com/client/v4/accounts/acct/ai/run/bge-m3?token={secret_token}",
            503,
            "Service Unavailable",
            {},
            io.BytesIO(b"unavailable"),
        )

    with caplog.at_level(logging.WARNING):
        status, res = service.run_search(
            store,
            {"query": "man writes notes on body", "visitor_id": "v1"},
            {"x-forwarded-for": "1.2.3.4"},
            embed_query=fail_embed,
        )

    assert status == 200
    assert res["mode"] == "bm25"
    assert len(res["results"]) == 1
    assert res["results"][0]["title"] == "Memento"

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    embed_warnings = [w for w in warnings if "Embedding search failed" in w]
    assert len(embed_warnings) == 1
    assert "HTTPError" in embed_warnings[0]
    assert "HTTP 503" in embed_warnings[0]
    assert secret_token not in embed_warnings[0]


def test_kill_langfuse_missing_at_startup_and_down_on_export(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(tracing, "_warned_missing_keys", False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    with caplog.at_level(logging.WARNING):
        t1 = tracing.Tracer()
        t2 = tracing.Tracer()
    assert not t1.enabled and not t2.enabled
    startup_warnings = [r.getMessage() for r in caplog.records if "Langfuse tracing disabled at startup" in r.getMessage()]
    assert len(startup_warnings) == 1
    assert "LANGFUSE_SECRET_KEY" in startup_warnings[0]

    # When enabled but Langfuse returns 401/500, search still succeeds without raising.
    caplog.clear()
    secret = "sk-lf-never-log-this"
    t_live = tracing.Tracer(public_key="pk-lf-test", secret_key=secret, base_url="https://cloud.langfuse.com")

    def fail_open(req, timeout=5):
        raise urllib.error.HTTPError(
            "https://cloud.langfuse.com/api/public/otel/v1/traces",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"message":"Invalid credentials"}'),
        )

    monkeypatch.setattr(tracing.urllib.request, "urlopen", fail_open)
    with caplog.at_level(logging.WARNING):
        t_live._send({"resourceSpans": []})
    msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("HTTP 401" in m for m in msgs)
    assert all(secret not in m for m in msgs)


def test_kill_llm_daily_cap_reached(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    movie = store.movie_rows["Q1"]
    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret")
    monkeypatch.setenv("BINGO_DAILY_EXPLANATIONS", "1")

    calls = []

    def ok_post(*a, **k):
        calls.append(1)
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "Matches Memento."}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 10},
        }

    monkeypatch.setattr(explain, "_post", ok_post)
    r1 = explain.explain(store, {"query": "first query"}, movie)
    assert r1["explanation_source"] == "groq"
    assert len(calls) == 1

    r2 = explain.explain(store, {"query": "second distinct query"}, movie)
    assert r2["explanation_source"] == "retrieval"
    assert r2["explanation_fallback_reason"] == "daily_cap"
    assert r2["explanation"] == explain.FALLBACK
    assert len(calls) == 1


def test_kill_db_write_guard_skips_writes_without_error(tmp_path, monkeypatch):
    pg = PostgresStore("postgresql://user:pass@localhost/db")
    monkeypatch.setenv("BINGO_DB_WRITE_LIMIT_BYTES", "100")

    queries: list[str] = []

    def fake_query(sql: str, params=(), binary: bool = False):
        queries.append(sql)
        if "pg_database_size" in sql:
            return [(500,)]
        if "FROM bingo.searches WHERE id" in sql:
            return []
        if "FROM bingo.movies WHERE qid" in sql:
            return [("Q1", "Memento", 2000, ["English"], ["Christopher Nolan"], ["Guy Pearce"], "Intro.", "https://en.wikipedia.org/wiki/Memento_(film)")]
        return []

    monkeypatch.setattr(pg, "_query", fake_query)

    # DB size 500 > limit 100 -> log_writes_allowed is False.
    assert pg.log_writes_allowed() is False

    # The generated explanation is not stored. Only a pending claim is closed with a fallback.
    sid = str(uuid.uuid4())
    pg.update_search_explanation(sid, {**explain.fallback("no_api_key"), "explanation": "Generated private text"})
    updates = [q for q in queries if "UPDATE bingo.searches" in q]
    assert len(updates) == 1
    assert updates[0].startswith("UPDATE bingo.searches SET explanation = NULL, explanation_source = 'retrieval'")
    assert "explanation_source = 'pending'" in updates[0]

    # Feedback on an unlogged search returns 200 saved=False, never an error.
    st, fb = service.run_feedback(
        pg,
        {"search_id": sid, "kind": "none_of_these"},
        {"x-forwarded-for": "1.2.3.4"},
    )
    assert st == 200
    assert fb["ok"] is True
    assert fb["saved"] is False
