"""Explanation claim recovery, half-open probe cleanup, and missing IP salt."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime

import explain
import pytest
from store import PostgresStore
from test_explanations import _make_store, _ok_post, _search

HEADERS = {"x-forwarded-for": "1.2.3.4"}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    explain.reset_state()
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("BINGO_ANTHROPIC_FALLBACK", raising=False)
    monkeypatch.delenv("BINGO_DAILY_EXPLANATIONS", raising=False)
    yield
    explain.reset_state()


def test_stale_pending_claim_can_be_reclaimed_and_old_write_is_ignored(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    sid = _search(store)["search_id"]
    calls = []
    monkeypatch.setattr(explain, "_post", _ok_post(calls))
    old = store.claim_search_explanation(sid)
    assert old is not None
    assert store.searches[sid]["explanation_claimed_at"] == old

    _, fresh = explain.run_explain(store, {"search_id": sid}, HEADERS)
    assert fresh["explanation_fallback_reason"] == "already_requested"
    assert calls == []

    stale = time.time() - 31
    store.searches[sid]["explanation_claimed_at"] = stale
    _, reclaimed = explain.run_explain(store, {"search_id": sid}, HEADERS)
    assert reclaimed["explanation_source"] == "groq"
    assert len(calls) == 1

    store.update_search_explanation(sid, explain.fallback("old_request"), stale)
    assert store.searches[sid]["explanation_source"] == "groq"


def _postgres(monkeypatch, failure=None, cleanup_failure=False):
    pg = PostgresStore("postgresql://user:pass@localhost/db")
    queries = []
    monkeypatch.setattr(pg, "log_writes_allowed", lambda: failure != "guard")

    def query(sql, params=(), binary=False):
        queries.append((sql, params))
        cleanup = sql.startswith("UPDATE bingo.searches SET explanation = NULL")
        if failure == "write" and sql.startswith("UPDATE bingo.searches SET explanation = %s"):
            raise RuntimeError("write failed")
        if cleanup and cleanup_failure:
            raise RuntimeError("database down")
        if sql.startswith("UPDATE bingo.searches SET explanation_source = 'pending'"):
            return [(datetime.now(UTC),)]
        return []

    monkeypatch.setattr(pg, "_query", query)
    return pg, queries


@pytest.mark.parametrize("failure,reason", [("guard", "write_guard"), ("write", "log_write_failed")])
def test_unsaved_explanation_clears_pending_to_fallback(monkeypatch, failure, reason):
    pg, queries = _postgres(monkeypatch, failure=failure)
    sid = str(uuid.uuid4())
    claimed = pg.claim_search_explanation(sid)
    pg.update_search_explanation(sid, {**explain.fallback("x"), "explanation": "Generated text"}, claimed)

    sql, params = queries[-1]
    assert sql.startswith("UPDATE bingo.searches SET explanation = NULL, explanation_source = 'retrieval'")
    assert "explanation_claimed_at = NULL" in sql
    assert "explanation_source = 'pending' AND explanation_claimed_at = %s" in sql
    assert params == (reason, sid, claimed)
    assert "Generated text" not in params


def test_failed_cleanup_leaves_claim_recoverable(monkeypatch):
    pg, queries = _postgres(monkeypatch, failure="write", cleanup_failure=True)
    sid = str(uuid.uuid4())
    claimed = pg.claim_search_explanation(sid)
    pg.update_search_explanation(sid, explain.fallback("x"), claimed)

    claim_sql, claim_params = queries[0]
    assert "explanation_claimed_at = clock_timestamp()" in claim_sql
    assert "explanation_source = 'pending' AND (explanation_claimed_at IS NULL OR" in claim_sql
    assert claim_params == (sid, 30)

    row = ("stored query", False, ["Q1"], "v1", None, "pending", None, True)
    monkeypatch.setattr(pg, "_query", lambda sql, params=(), binary=False: [row])
    assert pg.get_search_for_explain(sid)["explanation_claim_stale"] is True


def test_unexpected_error_after_claim_saves_fallback(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    sid = _search(store)["search_id"]

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(explain, "explain", boom)
    status, result = explain.run_explain(store, {"search_id": sid}, HEADERS)
    assert status == 200
    assert result["explanation_fallback_reason"] == "explanation_failed"
    assert store.searches[sid]["explanation_source"] == "retrieval"


@pytest.mark.parametrize("mode", ["counter_error", "bad_limit", "daily_cap", "deadline", "timeout", "success"])
def test_half_open_probe_is_released_on_every_path(tmp_path, monkeypatch, mode):
    store = _make_store(tmp_path)
    movie = store.movie_rows["Q1"]
    explain._record_groq_failure(rate_limited=True)
    explain._groq_blocked_until = 0.0

    calls = []
    monkeypatch.setattr(explain, "_post", _ok_post(calls))
    if mode == "counter_error":
        def boom(*args, **kwargs):
            raise RuntimeError("counter down")
        monkeypatch.setattr(store, "bump", boom)
    elif mode == "bad_limit":
        monkeypatch.setenv("BINGO_DAILY_EXPLANATIONS", "not-a-number")
    elif mode == "daily_cap":
        monkeypatch.setenv("BINGO_DAILY_EXPLANATIONS", "0")
    elif mode == "deadline":
        original = explain._acquire_groq

        def acquire_then_expire():
            acquired = original()
            clock[0] += 20
            return acquired

        clock = [time.monotonic()]
        monkeypatch.setattr(explain.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(explain, "_acquire_groq", acquire_then_expire)
    elif mode == "timeout":
        def fail(*args, **kwargs):
            assert explain._groq_probe_in_flight
            raise TimeoutError("timed out")
        monkeypatch.setattr(explain, "_post", fail)

    explain.explain(store, {"query": "memory loss"}, movie)
    assert explain._groq_probe_in_flight is False
    explain._groq_blocked_until = 0.0
    assert explain._groq_acquire() is True


def test_normal_request_does_not_release_another_requests_probe():
    _, old = explain._acquire_groq()
    explain._record_groq_failure(rate_limited=True)
    explain._groq_blocked_until = 0.0
    allowed, probe = explain._acquire_groq()
    assert allowed and probe is not None
    explain._groq_release_probe(old)
    assert explain._groq_probe_in_flight is True
    explain._groq_release_probe(probe)
    assert explain._groq_probe_in_flight is False


def test_missing_ip_salt_fails_closed(tmp_path, monkeypatch):
    store = _make_store(tmp_path)
    sid = _search(store)["search_id"]
    calls = []
    monkeypatch.setattr(explain, "_post", _ok_post(calls))
    monkeypatch.delenv("IP_HASH_SALT", raising=False)

    status, result = explain.run_explain(store, {"search_id": sid}, HEADERS)
    assert status == 200
    assert result["explanation"] == explain.FALLBACK
    assert result["explanation_fallback_reason"] == "rate_limit_unavailable"
    assert calls == []
    assert store.searches[sid].get("explanation_source") is None
