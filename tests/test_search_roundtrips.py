import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from wsgiref.util import setup_testing_defaults

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import background
import service
import store as store_module
import wsgi
from store import PostgresStore
from test_phase_b import HEADERS, embed_fail, embed_ok, make_store


class FakePostgres(PostgresStore):
    def __init__(self, memory):
        super().__init__("unused")
        self.memory = memory
        self.calls = []
        self.loads = 0
        self.sha = "v1"
        self.limit = None
        self.release = threading.Event()
        self.release.set()
        self.fail_finish = False

    def begin_search(self, query_digest, context, visitor_id, ip_hash, minute, day,
                     per_minute, per_day, global_daily):
        self.calls.append("begin")
        if self.limit:
            return {"limit": self.limit}
        import hashlib
        raw = f"{query_digest}:{len(self.memory.corpus_version().encode())}:{self.memory.corpus_version()}:{context}"
        key = hashlib.sha256(raw.encode()).hexdigest()
        return {
            "corpus_version": self.memory.corpus_version(),
            "index_sha": self.sha,
            "cache_key": key,
            "cached": self.memory.cache_get(key),
        }

    def load_bm25_bytes(self):
        self.loads += 1
        return self.memory.load_bm25_bytes()

    def search_with_details(self, vector, limit, extra_ids):
        self.calls.append("combined")
        vectors = self.memory.vector_search(vector, limit)
        ids = list(dict.fromkeys([v["id"] for v in vectors] + list(extra_ids)))
        return {"vectors": vectors, "movies": self.memory.movies(ids)}

    def movies(self, qids):
        self.calls.append("movies")
        return self.memory.movies(qids)

    def finish_search(self, row, cache_key, cache_value, ttl, max_bytes, index_sha, catalog_revision=None):
        self.calls.append("finish")
        assert self.release.wait(5)
        if self.fail_finish:
            raise RuntimeError("write failed")
        if cache_key is not None and index_sha == self.sha:
            self.memory.cache_put(cache_key, "search", cache_value, ttl, max_bytes)
        self.memory.log_search(row)

    def log_search(self, row):
        self.memory.log_search(row)

    def search_exists(self, search_id):
        return self.memory.search_exists(search_id)

    def save_feedback(self, *args):
        self.memory.save_feedback(*args)

    def save_feedback_limited(self, *args):
        return self.memory.save_feedback_limited(*args)


@pytest.fixture
def pg(tmp_path, monkeypatch):
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    service._INDEX_CACHE.clear()
    fake = FakePostgres(make_store(tmp_path))
    yield fake
    fake.release.set()
    background.flush()
    service._INDEX_CACHE.clear()


def search(pg, query="bear honey", embed=embed_ok):
    return service.run_search(pg, {"query": query, "visitor_id": "v1"}, HEADERS, embed)


def test_combined_queries_cache_and_warm_index(pg):
    _, first = search(pg)
    background.flush()
    assert pg.calls == ["begin", "combined", "finish"]
    assert first["mode"] == "hybrid"

    pg.calls.clear()
    _, second = search(pg)
    background.flush()
    assert second["cache_hit"] is True
    assert pg.calls == ["begin", "finish"]
    assert second["results"] == first["results"]

    pg.calls.clear()
    search(pg, "wake up memories")
    background.flush()
    assert pg.calls == ["begin", "combined", "finish"]
    assert pg.loads == 1

    rows = list(pg.memory.searches.values())
    assert len(rows) == 3
    assert rows[0]["bm25_ids"] == rows[1]["bm25_ids"]
    assert rows[0]["vector_ids"] == rows[1]["vector_ids"]

    pg.sha = "v2"
    search(pg, "space station")
    background.flush()
    assert pg.loads == 2


@pytest.mark.parametrize("limit", ["minute", "day", "global"])
def test_combined_limits_stop_search(pg, limit):
    pg.limit = limit
    with pytest.raises(service.ApiError) as err:
        search(pg)
    assert err.value.status == 429
    assert pg.calls == ["begin"]
    assert pg.loads == 0


def test_embedding_failure_is_logged_but_not_cached(pg):
    _, body = search(pg, embed=embed_fail)
    background.flush()
    assert body["mode"] == "bm25"
    assert not pg.memory.cache
    assert len(pg.memory.searches) == 1


def test_failed_combined_write_keeps_log(pg):
    pg.fail_finish = True
    status, body = search(pg)
    background.flush()
    assert status == 200
    assert body["search_id"] in pg.memory.searches


def test_wsgi_sends_response_before_waiting_for_writes(pg, monkeypatch):
    monkeypatch.setattr(wsgi, "get_store", lambda: pg)
    monkeypatch.setattr(wsgi, "get_tracer", lambda: None)
    monkeypatch.setattr(service, "cloudflare_embed_query", embed_ok)
    pg.release.clear()
    raw = json.dumps({"query": "bear honey", "visitor_id": "v1"}).encode()
    env = {}
    setup_testing_defaults(env)
    env.update({
        "PATH_INFO": "/api/search",
        "REQUEST_METHOD": "POST",
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": io.BytesIO(raw),
    })
    response = iter(wsgi.app(env, lambda status, headers: None))
    body = json.loads(next(response))
    assert body["results"]
    assert not pg.memory.searches

    with ThreadPoolExecutor(max_workers=1) as pool:
        feedback = pool.submit(
            service.run_feedback, pg, {"search_id": body["search_id"], "kind": "none_of_these"}
        )
        pg.release.set()
        assert feedback.result(timeout=5)[0] == 200
    assert list(response) == []
    assert body["search_id"] in pg.memory.searches


def test_database_connections_are_reused_across_threads(monkeypatch):
    # CI installs the root dependencies, which do not include psycopg.
    psycopg = SimpleNamespace(
        OperationalError=type("OperationalError", (Exception,), {}),
        InterfaceError=type("InterfaceError", (Exception,), {}),
        ProgrammingError=type("ProgrammingError", (Exception,), {}),
    )
    monkeypatch.setitem(sys.modules, "psycopg", psycopg)

    connections = []

    class Cursor:
        description = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, params):
            if sql == "disconnect" and getattr(self.conn, "dead", False):
                self.conn.closed = True
                raise psycopg.OperationalError("lost")
            if sql == "invalid":
                raise psycopg.ProgrammingError("invalid")

        def fetchall(self):
            return [(1,)]

    class Connection:
        closed = False

        def cursor(self, **kwargs):
            return Cursor(self)

        def close(self):
            self.closed = True

    def connect(*args, **kwargs):
        assert kwargs["prepare_threshold"] is None
        conn = Connection()
        connections.append(conn)
        return conn

    psycopg.connect = connect
    pg = store_module.PostgresStore("unused")

    for _ in range(3):
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(pg._query, "select 1").result() == [(1,)]
    assert len(connections) == 1

    with pytest.raises(psycopg.ProgrammingError):
        pg._query("invalid")
    assert pg._query("select 1") == [(1,)]
    assert len(connections) == 1

    # The server closed the idle connection. The next query retries once on a new connection.
    connections[0].dead = True
    assert pg._query("disconnect") == [(1,)]
    assert connections[0].closed
    assert len(connections) == 2

    # If the new connection also fails, the error is raised and not retried again.
    for conn in connections:
        conn.dead = True

    def connect_dead(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.dead = True
        return conn

    psycopg.connect = connect_dead
    with pytest.raises(psycopg.OperationalError):
        pg._query("disconnect")
    assert len(connections) == 3
    psycopg.connect = connect
    assert pg._query("select 1") == [(1,)]
    assert len(connections) == 4


def test_python_functions_run_in_mumbai():
    config = json.loads((ROOT / "vercel.json").read_text())
    assert config["regions"] == ["bom1"]
    assert config["services"]["backend"]["functions"]["api/wsgi.py"]["regions"] == ["bom1"]


def test_roundtrip_migration_is_portable():
    sql = (ROOT / "supabase" / "migrations" / "0002_bingo_search_roundtrips.sql").read_text()
    assert "CREATE SCHEMA" not in sql
    assert "public." not in sql
    for name in ["begin_search", "search_with_details", "finish_search"]:
        assert f"CREATE OR REPLACE FUNCTION bingo.{name}" in sql
        assert f"REVOKE ALL ON FUNCTION bingo.{name}" in sql
