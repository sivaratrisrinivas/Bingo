import io
import json
import sys
import urllib.error
from contextlib import contextmanager
from pathlib import Path
from wsgiref.util import setup_testing_defaults

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("api", "ingest", "scripts"):
    sys.path.insert(0, str(ROOT / folder))

import explain
import load_catalog
import service
import wsgi
from test_phase_b import HEADERS, embed_ok, make_store

TITLES = ["Dude, Where's My Car?", "100% Love (2011 film)", "Bear Tales"]


class CatalogDB:
    """Small in-memory database for exercising the full catalog loader."""

    def __init__(self):
        self.movies = {}
        self.chunks = {}
        self.index = None
        self.cache = ["cached search"]
        self.revision = 0
        self.writes = []
        self.result = []

    @contextmanager
    def cursor(self):
        yield self

    @contextmanager
    def pipeline(self):
        yield

    def commit(self):
        pass

    def fetchall(self):
        return [list(row) for row in self.result]

    def fetchone(self):
        return self.result[0] if self.result else None

    def execute(self, sql, params=()):
        sql = " ".join(sql.split())
        if sql.startswith("SELECT") and "FROM bingo.movies" in sql:
            self.result = list(self.movies.values())
        elif sql.startswith("SELECT") and "FROM bingo.movie_chunks" in sql:
            if "count(*)" in sql:
                self.result = [(sum(1 for c in self.chunks.values() if c[8]), 0)]
            else:
                self.result = list(self.chunks.values())
        elif sql.startswith("SELECT content") and "FROM bingo.artifacts" in sql:
            self.result = [self.index] if self.index else []
        elif sql.startswith("INSERT INTO bingo.movies"):
            values = list(params)
            self.movies[values[0]] = values
            self.writes.append("movies")
            self.revision += 1
        elif sql.startswith("INSERT INTO bingo.movie_chunks"):
            chunk_id, qid, chunk_index, text, words, content_hash, vector, model, embedded_hash, revid, version = params
            self.chunks[chunk_id] = (
                qid, chunk_index, text, words, content_hash, revid, version, chunk_id,
                vector is not None, model, embedded_hash,
            )
            self.writes.append("chunks")
            self.revision += 1
        elif sql.startswith("INSERT INTO bingo.artifacts"):
            self.index = (params[0], params[3])
            self.writes.append("index")
            self.revision += 1
        elif sql.startswith("DELETE FROM bingo.cache"):
            self.cache.clear()
            self.writes.append("cache")
        else:
            raise AssertionError(f"Unexpected SQL: {sql}")


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_catalog_reload_writes_encoded_urls_and_unchanged_load_changes_nothing(tmp_path):
    films, documents, chunks = [], [], []
    for i, title in enumerate(TITLES, 1):
        qid = f"Q{i}"
        raw = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
        films.append({
            "qid": qid, "title": title, "intro": "A movie introduction.", "plot": "A movie plot.",
            "wikipedia_title": title, "wikipedia_url": raw,
        })
        documents.append({"id": qid, "title": title, "intro": "A movie introduction.", "wikipedia_url": raw})
        chunks.append({
            "qid": qid, "chunk_index": 1, "text": title, "words": 2, "content_hash": f"hash{i}",
            "chunk_id": f"{qid}#1",
        })
    write_jsonl(tmp_path / "films.jsonl", films)
    write_jsonl(tmp_path / "documents.jsonl", documents)
    write_jsonl(tmp_path / "chunks.jsonl", chunks)

    db = CatalogDB()
    expected = [
        "https://en.wikipedia.org/wiki/Dude,_Where's_My_Car%3F",
        "https://en.wikipedia.org/wiki/100%25_Love_(2011_film)",
        "https://en.wikipedia.org/wiki/Bear_Tales",
    ]
    url_column = load_catalog.MOVIE_COLUMNS.index("wikipedia_url")

    first = load_catalog.load(db, tmp_path, "full")
    assert first["catalog_changed"] is True
    assert [row[url_column] for row in db.movies.values()] == expected

    # An existing database may still contain URLs written before encoding was added.
    db.movies["Q1"][url_column] = films[0]["wikipedia_url"]
    db.movies["Q2"][url_column] = films[1]["wikipedia_url"]
    db.writes.clear()
    repaired = load_catalog.load(db, tmp_path, "full")
    assert repaired["catalog_changed"] is True
    assert db.writes == ["movies", "movies", "cache"]
    assert [row[url_column] for row in db.movies.values()] == expected

    db.writes.clear()
    db.cache = ["cached search"]
    revision = db.revision
    second = load_catalog.load(db, tmp_path, "full")
    assert second["catalog_changed"] is False
    assert db.writes == []
    assert db.revision == revision
    assert db.cache == ["cached search"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    service._INDEX_CACHE.clear()
    s = make_store(tmp_path)
    monkeypatch.setattr(wsgi, "get_store", lambda: s)
    monkeypatch.setattr(wsgi, "get_tracer", lambda: None)
    monkeypatch.setattr(service, "cloudflare_embed_query", embed_ok)
    yield s
    service._INDEX_CACHE.clear()


@pytest.mark.parametrize(
    ("raw", "encoded"),
    [
        ("https://en.wikipedia.org/wiki/Dude,_Where's_My_Car?",
         "https://en.wikipedia.org/wiki/Dude,_Where's_My_Car%3F"),
        ("https://en.wikipedia.org/wiki/100%_Love_(2011_film)",
         "https://en.wikipedia.org/wiki/100%25_Love_(2011_film)"),
        ("https://en.wikipedia.org/wiki/100%25_Love_(2011_film)",
         "https://en.wikipedia.org/wiki/100%25_Love_(2011_film)"),
        (None, None),
    ],
)
def test_cache_hit_returns_encoded_wikipedia_urls(store, raw, encoded):
    body = {"query": "bear honey", "visitor_id": "v1"}
    store.movie_rows["Q2"]["wikipedia_url"] = raw
    _, first = service.run_search(store, body, HEADERS, embed_ok)
    assert {r["id"]: r["wikipedia_url"] for r in first["results"]}["Q2"] == encoded

    cached = next(iter(store.cache.values()))["value"]
    for result in cached["results"]:
        result["wikipedia_url"] = raw

    status, second = service.run_search(store, body, HEADERS, embed_ok)
    assert status == 200 and second["cache_hit"] is True
    assert second["results"]
    assert all(r["wikipedia_url"] == encoded for r in second["results"])
    assert all(r["wikipedia_url"] == raw for r in cached["results"])


def call(stream=False):
    raw = json.dumps({"query": "bear honey", "visitor_id": "v1"}).encode()
    env = {}
    setup_testing_defaults(env)
    env.update({
        "PATH_INFO": "/api/search",
        "REQUEST_METHOD": "POST",
        "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": io.BytesIO(raw),
        "HTTP_X_FORWARDED_FOR": "203.0.113.9",
    })
    if stream:
        env["HTTP_ACCEPT"] = "application/x-ndjson, application/json"
    captured = {}

    def start_response(status, headers):
        captured["status"] = status

    response = wsgi.app(env, start_response)
    data = b"".join(response).decode()
    items = [json.loads(line) for line in data.splitlines() if line]
    combined = dict(items[0])
    for item in items[1:]:
        combined.update(item)
    return captured["status"], combined


@pytest.fixture
def providers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq")
    state = {"calls": [], "groq": "ok", "anthropic": 400}

    def open_request(req, timeout):
        provider = "groq" if req.full_url == explain.GROQ_URL else "anthropic"
        assert req.full_url in (explain.GROQ_URL, explain.ANTHROPIC_URL)
        state["calls"].append(provider)
        outcome = state[provider]
        if isinstance(outcome, int):
            message = b'{"error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}'
            raise urllib.error.HTTPError(req.full_url, outcome, "error", {}, io.BytesIO(message))
        if isinstance(outcome, Exception):
            raise outcome
        if provider == "groq":
            data = {"choices": [{"message": {"content": "A bear steals honey from a village."},
                                 "finish_reason": "stop"}]}
        else:
            data = {"content": [{"type": "text", "text": "A bear steals honey."}], "stop_reason": "end_turn"}
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(explain._opener, "open", open_request)
    return state


def enable_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    monkeypatch.setenv("BINGO_ANTHROPIC_FALLBACK", "1")


def assert_plain_results(status, body):
    assert status.startswith("200")
    assert body["results"]
    assert "error" not in body
    assert body["explanation_source"] == "retrieval"
    assert body["explanation"] == explain.FALLBACK


@pytest.mark.parametrize("stream", [False, True])
def test_groq_explains_first_result(store, providers, monkeypatch, stream):
    enable_anthropic(monkeypatch)
    status, body = call(stream)
    assert status.startswith("200")
    assert body["explanation"] == "A bear steals honey from a village."
    assert body["explanation_source"] == "groq"
    assert providers["calls"] == ["groq"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure", [429, 500, TimeoutError("timed out")])
def test_groq_failure_returns_plain_retrieval(store, providers, stream, failure):
    providers["groq"] = failure
    status, body = call(stream)
    assert_plain_results(status, body)
    assert providers["calls"] == ["groq"]


def test_anthropic_is_not_called_unless_enabled(store, providers, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic")
    providers["groq"] = 500
    assert_plain_results(*call(True))
    assert providers["calls"] == ["groq"]


@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_credit_error_is_not_retried(store, providers, monkeypatch, stream):
    enable_anthropic(monkeypatch)
    providers["groq"] = 429
    providers["anthropic"] = 400
    assert_plain_results(*call(stream))
    assert providers["calls"] == ["groq", "anthropic"]

    # Later searches skip Anthropic while it is known to be unavailable.
    assert_plain_results(*call(stream))
    assert providers["calls"] == ["groq", "anthropic", "groq"]


@pytest.mark.parametrize("failure", [500, TimeoutError("timed out")])
def test_other_anthropic_errors_return_plain_retrieval(store, providers, monkeypatch, failure):
    enable_anthropic(monkeypatch)
    providers["groq"] = 500
    providers["anthropic"] = failure
    assert_plain_results(*call(True))
    assert providers["calls"] == ["groq", "anthropic"]


def test_enabled_anthropic_can_explain(store, providers, monkeypatch):
    enable_anthropic(monkeypatch)
    providers["groq"] = 500
    providers["anthropic"] = "ok"
    status, body = call()
    assert status.startswith("200")
    assert body["explanation_source"] == "anthropic"
    assert providers["calls"] == ["groq", "anthropic"]


def test_stream_sends_results_before_explanation(store, providers):
    raw = json.dumps({"query": "bear honey", "visitor_id": "v1"}).encode()
    env = {}
    setup_testing_defaults(env)
    env.update({
        "PATH_INFO": "/api/search", "REQUEST_METHOD": "POST", "CONTENT_LENGTH": str(len(raw)),
        "wsgi.input": io.BytesIO(raw), "HTTP_ACCEPT": "application/x-ndjson",
    })
    response = iter(wsgi.app(env, lambda status, headers: None))
    first = json.loads(next(response))
    assert first["results"]
    assert providers["calls"] == []
    second = json.loads(next(response))
    assert second["explanation_source"] == "groq"
    assert list(response) == []


def test_daily_explanation_limit_returns_plain_retrieval(store, providers, monkeypatch):
    monkeypatch.setenv("BINGO_DAILY_EXPLANATIONS", "0")
    assert_plain_results(*call())
    assert providers["calls"] == []
