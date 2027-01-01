"""Polling for a search row written by another server instance."""

from __future__ import annotations

import uuid

import explain
import pytest
from store import PostgresStore
from test_explanations import _ok_post


@pytest.fixture
def setup(monkeypatch):
    explain.reset_state()
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.delenv("BINGO_ANTHROPIC_FALLBACK", raising=False)
    monkeypatch.delenv("BINGO_DB_WRITE_LIMIT_BYTES", raising=False)

    class Clock:
        now = 100.0
        def __init__(self):
            self.sleeps = []

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.sleeps.append(seconds)
            self.now += seconds

    clock = Clock()
    monkeypatch.setattr(explain, "time", clock)
    pg = PostgresStore("postgresql://user:pass@localhost/db")
    state = {"size": 1000, "lookups": 0, "visible_at": None, "db_error": False}

    def query(sql, params=(), binary=False):
        if "pg_database_size" in sql:
            return [(state["size"],)]
        if sql.startswith("SELECT query_text"):
            state["lookups"] += 1
            if state["db_error"]:
                raise RuntimeError("database down")
            if state["visible_at"] is not None and clock.now - 100.0 >= state["visible_at"] - 1e-9:
                return [("memory loss", False, ["Q1"], "v1", None, None, None, False)]
            return []
        return []

    monkeypatch.setattr(pg, "_query", query)
    yield pg, clock, state
    explain.reset_state()


def test_polls_until_another_instance_writes_search(setup):
    pg, clock, state = setup
    state["visible_at"] = 0.5
    row = explain._load_search(pg, str(uuid.uuid4()))
    assert row is not None
    assert row["query_text"] == "memory loss"
    assert clock.sleeps == [0.25, 0.25]
    assert state["lookups"] == 3


def test_polling_stops_after_three_seconds_and_fails_closed(setup, monkeypatch):
    pg, clock, _ = setup
    calls = []
    monkeypatch.setattr(explain, "_post", _ok_post(calls))
    status, result = explain.run_explain(pg, {"search_id": str(uuid.uuid4())}, {"x-forwarded-for": "1.2.3.4"})
    assert status == 200
    assert result["explanation_fallback_reason"] == "search_unverified"
    assert sum(clock.sleeps) == pytest.approx(3.0)
    assert calls == []


def test_polling_returns_early_when_write_guard_is_active(setup, monkeypatch):
    pg, clock, state = setup
    state["size"] = 500
    monkeypatch.setenv("BINGO_DB_WRITE_LIMIT_BYTES", "100")
    calls = []
    monkeypatch.setattr(explain, "_post", _ok_post(calls))
    status, result = explain.run_explain(pg, {"search_id": str(uuid.uuid4())}, {"x-forwarded-for": "1.2.3.4"})
    assert status == 200
    assert result["explanation_fallback_reason"] == "search_unverified"
    assert clock.sleeps == []
    assert calls == []


def test_existing_search_does_not_wait(setup):
    pg, clock, state = setup
    state["visible_at"] = 0
    assert explain._load_search(pg, str(uuid.uuid4())) is not None
    assert clock.sleeps == []
