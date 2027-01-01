import shutil
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("api", "ingest", "scripts"):
    sys.path.insert(0, str(ROOT / folder))

import background
import build_index
import embed_missing
import service
import store as store_module
from store import PostgresStore
from test_phase_b import HEADERS, embed_ok, make_store

import ingest


class OperationalError(Exception):
    sqlstate = None


class QueryCanceled(OperationalError):
    sqlstate = "57014"


class ServerOperationalError(OperationalError):
    sqlstate = "55P03"


@pytest.fixture
def fake_db(monkeypatch):
    monkeypatch.delenv("BINGO_DB_WRITE_LIMIT_BYTES", raising=False)
    state = SimpleNamespace(connections=[], calls=[], error=None, size=100)

    class Cursor:
        description = True

        def __init__(self, conn):
            self.conn = conn
            self.rows = [(1,)]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params):
            state.calls.append((sql, params))
            if state.error is not None:
                error = state.error
                state.error = None
                if getattr(error, "lose", False):
                    self.conn.closed = True
                raise error
            if "pg_database_size" in sql:
                self.rows = [(state.size,)]
            elif "bingo.finish_search" in sql:
                self.rows = [(state.size,)] if params[-2] else [(None,)]
            elif "bingo.save_feedback" in sql:
                self.rows = [("ok",)]
            else:
                self.rows = [(1,)]

        def fetchall(self):
            return self.rows

    class Connection:
        closed = False

        def cursor(self, **kwargs):
            return Cursor(self)

        def close(self):
            self.closed = True

    def connect(*args, **kwargs):
        conn = Connection()
        state.connections.append(conn)
        return conn

    module = SimpleNamespace(
        OperationalError=OperationalError,
        InterfaceError=type("InterfaceError", (Exception,), {}),
        connect=connect,
    )
    monkeypatch.setitem(sys.modules, "psycopg", module)
    state.store = PostgresStore("unused")
    return state


@pytest.mark.parametrize("error_class", [QueryCanceled, ServerOperationalError])
def test_does_not_retry_errors_that_are_not_connection_loss(fake_db, error_class):
    db = fake_db.store
    db._query("select 1")
    fake_db.error = error_class("failed")
    fake_db.calls.clear()
    with pytest.raises(error_class):
        db._query("select 2")
    assert [sql for sql, _ in fake_db.calls] == ["select 2"]
    assert len(fake_db.connections) == 1


def test_canceled_query_is_not_retried_even_if_connection_closed(fake_db):
    db = fake_db.store
    db._query("select 1")
    error = QueryCanceled("canceled")
    error.lose = True
    fake_db.error = error
    fake_db.calls.clear()
    with pytest.raises(QueryCanceled):
        db._query("select 2")
    assert len(fake_db.calls) == 1


def test_feedback_retry_reuses_request_id(fake_db):
    db = fake_db.store
    now = datetime.now(UTC)
    args = (str(uuid.uuid4()), "none_of_these", None, None, "ip", now, now, 20, 200, 5)
    db._query("select 1")
    db.log_writes_allowed()
    error = OperationalError("lost")
    error.lose = True
    fake_db.error = error
    fake_db.calls.clear()
    assert db.save_feedback_limited(*args) == "ok"
    assert db.save_feedback_limited(*args) == "ok"
    ids = [params[-1] for _, params in fake_db.calls]
    assert len(ids) == 3
    assert ids[0] == ids[1]
    assert ids[2] != ids[0]


def finish(db):
    db.finish_search({"id": str(uuid.uuid4())}, None, None, timedelta(days=7), 1000, "sha", "1")


def test_storage_guard_skips_logs_and_feedback_and_checks_once_a_minute(fake_db, monkeypatch):
    db = fake_db.store
    clock = [100.0]
    monkeypatch.setattr(store_module.time, "monotonic", lambda: clock[0])
    fake_db.size = 400 * 1024 * 1024 + 1

    finish(db)
    assert fake_db.calls[-1][1][-3:] == (True, True, 400 * 1024 * 1024)
    finish(db)
    assert fake_db.calls[-1][1][-3:-1] == (False, False)

    before = len(fake_db.calls)
    now = datetime.now(UTC)
    assert db.save_feedback_limited(str(uuid.uuid4()), "none_of_these", None, None, "ip", now, now,
                                    20, 200, 5) == "skipped"
    db.log_search({"id": str(uuid.uuid4())})
    assert len(fake_db.calls) == before

    clock[0] += 59
    assert db.log_writes_allowed() is False
    assert len(fake_db.calls) == before

    clock[0] += 1
    fake_db.size = 400 * 1024 * 1024
    assert db.log_writes_allowed() is True
    assert len(fake_db.calls) == before + 1


def test_storage_guard_uses_configured_limit(fake_db, monkeypatch):
    monkeypatch.setenv("BINGO_DB_WRITE_LIMIT_BYTES", "50")
    fake_db.size = 51
    assert fake_db.store.log_writes_allowed() is False


def test_search_still_returns_results_when_log_writes_are_skipped(tmp_path, monkeypatch, fake_db):
    from test_search_roundtrips import FakePostgres

    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    service._INDEX_CACHE.clear()
    pg = FakePostgres(make_store(tmp_path))
    pg._size_checked_at = 10**12
    pg._skip_logs = True
    skipped = []

    def finish_search(*args):
        skipped.append(not pg.log_writes_allowed())

    pg.finish_search = finish_search
    try:
        status, body = service.run_search(pg, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_ok)
        background.flush()
        assert status == 200 and body["results"]
        assert skipped == [True]
        status, feedback = service.run_feedback(
            pg, {"search_id": str(uuid.uuid4()), "kind": "none_of_these"}, HEADERS
        )
        assert status == 200
        assert feedback["saved"] is False
    finally:
        service._INDEX_CACHE.clear()


def test_slow_trace_does_not_block_database_writes(monkeypatch):
    from tracing import Tracer

    started = threading.Event()
    release = threading.Event()
    wrote = threading.Event()

    tracer = Tracer("public", "secret")

    def slow_send(payload):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(tracer, "_send", slow_send)
    try:
        with background.collect() as futures:
            tracer.trace("search", str(uuid.uuid4()), {})
            assert started.wait(2)
            background.submit(wrote.set)
        assert len(futures) == 2
        assert wrote.wait(2)
        background.flush(timeout=2)
        assert not futures[0].done()
    finally:
        release.set()
    background.wait_for(futures, timeout=2)
    assert all(f.done() for f in futures)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Dude, Where's My Car?", "Dude,_Where's_My_Car%3F"),
        ("100% Love (2011 film)", "100%25_Love_(2011_film)"),
        ("100%20 film", "100%2520_film"),
        ("What #1", "What_%231"),
        ("Memento", "Memento"),
        ("Salaar: Part 1 – Ceasefire", "Salaar:_Part_1_–_Ceasefire"),
    ],
)
def test_wikipedia_urls_are_encoded(title, expected):
    url = ingest.wikipedia_url(title)
    assert url == "https://en.wikipedia.org/wiki/" + expected
    assert build_index.encode_wikipedia_url(url) == url
    assert service.card({"wikipedia_url": "https://en.wikipedia.org/wiki/Why_Him?"}, {"id": "Q1"})[
        "wikipedia_url"
    ] == "https://en.wikipedia.org/wiki/Why_Him%3F"


def test_global_daily_limit_default_and_override(tmp_path, monkeypatch):
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.delenv("BINGO_GLOBAL_DAILY_SEARCHES", raising=False)
    assert service.global_daily_searches() == 1000
    monkeypatch.setenv("BINGO_GLOBAL_DAILY_SEARCHES", "1")
    store = make_store(tmp_path)
    body = {"query": "bear honey", "visitor_id": "v1"}
    assert service.run_search(store, body, HEADERS, embed_ok)[0] == 200
    with pytest.raises(service.ApiError) as err:
        service.run_search(store, body, HEADERS, embed_ok)
    assert err.value.status == 429


def test_index_fallback_keeps_intro_preview(tmp_path, monkeypatch):
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    monkeypatch.delenv("BINGO_GLOBAL_DAILY_SEARCHES", raising=False)
    service._INDEX_CACHE.clear()
    store = make_store(tmp_path)
    monkeypatch.setattr(store, "movies", lambda ids: {})
    try:
        _, body = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_ok)
        assert body["results"]
        assert any(r["intro"] for r in body["results"])
    finally:
        service._INDEX_CACHE.clear()


@pytest.fixture
def embedding_db(monkeypatch):
    from test_embed_missing import FakeDB

    db = FakeDB()
    monkeypatch.setenv("SUPABASE_DB_URL", "test-db")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "test")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "test")
    monkeypatch.setattr(embed_missing, "connect", lambda: db)
    monkeypatch.setattr(sys, "argv", ["embed_missing.py"])
    return db


def test_embed_missing_noop_does_not_save_metadata(embedding_db, monkeypatch):
    for row in embedding_db.rows.values():
        row["vector"] = [0.1] * 1024
    monkeypatch.setattr(embed_missing, "save_metadata", lambda *a, **k: pytest.fail("metadata written"))
    assert embed_missing.main() == 0
    assert getattr(embedding_db, "cache_clears", 0) == 0


def test_opt_out_uses_memory_when_localstorage_cannot_be_written():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not installed")
    page = (ROOT / "app" / "page.tsx").read_text()
    source = page[page.index("// Some browsers block localStorage."):page.index("function visitorId()")]
    # CI runs Python tests before installing the web dependencies, so remove the type annotations here.
    source = (source.replace(": Record<string, string>", "")
              .replace("new Set<string>()", "new Set()")
              .replace("(key: string): string | null", "(key)")
              .replace("(key: string, value: string)", "(key, value)"))
    setup = """
const assert = require("assert");
const values = {bingo_opt_out: "0"};
let fail = true;
global.localStorage = {
  getItem: (k) => values[k] ?? null,
  setItem: (k, v) => { if (fail) throw new Error("full"); values[k] = v; },
};
"""
    checks = """
writeStored("bingo_opt_out", "1");
assert.strictEqual(readStored("bingo_opt_out"), "1");
fail = false;
writeStored("bingo_opt_out", "0");
values.bingo_opt_out = "1";
assert.strictEqual(readStored("bingo_opt_out"), "1");
"""
    result = subprocess.run([node, "-e", setup + source + checks], cwd=ROOT, capture_output=True, text=True,
                            timeout=20, check=False)
    assert result.returncode == 0, result.stderr
