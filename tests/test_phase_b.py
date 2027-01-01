import json
import sys
import uuid
from datetime import timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "ingest"))

import privacy
import service
from index import BM25Index
from store import MemoryStore

DOCS = [
    {"id": "Q1", "title": "Memory Hotel", "intro": "A man wakes up with notes written on his body.", "plot": "He cannot make new memories and tattoos clues on himself."},
    {"id": "Q2", "title": "Bear Tales", "intro": "A brown bear steals honey from a village.", "plot": "The bear returns the honey."},
    {"id": "Q3", "title": "Space Run", "intro": "Astronauts race to fix a broken station.", "plot": "They repair the station in time."},
    {"id": "Q4", "title": "Zombie Town", "intro": "A zombie apocalypse hits a quiet town.", "plot": "The town survives."},
    {"id": "Q5", "title": "Honey Heist", "intro": "Thieves plan to steal honey, then a bear shows up.", "plot": "The heist fails."},
    {"id": "Q6", "title": "Quiet Night", "intro": "Nothing happens at all.", "plot": "Everyone sleeps."},
]


def make_store(tmp_path):
    index = BM25Index.build(DOCS)
    path = tmp_path / "bm25.json.gz"
    index.to_json_gz(path)
    movies = {
        d["id"]: {
            "id": d["id"],
            "title": d["title"],
            "year": 2000,
            "languages": ["English"],
            "directors": [],
            "cast": [],
            "intro": d["intro"],
            "wikipedia_url": "https://en.wikipedia.org/wiki/" + d["title"].replace(" ", "_"),
        }
        for d in DOCS
    }
    vectors = [
        {"qid": "Q6", "vector": [0.0, 1.0]},
        {"qid": "Q1", "vector": [1.0, 0.0]},
    ]
    return MemoryStore(path.read_bytes(), movies, vectors)


class Headers(dict):
    def get(self, key, default=None):
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


class FakeTracer:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def trace(self, *args, **kwargs):
        if self.fail:
            raise RuntimeError("langfuse down")
        self.calls.append((args, kwargs))


HEADERS = Headers({"X-Forwarded-For": "203.0.113.9, 10.0.0.1"})


@pytest.fixture(autouse=True)
def salt(monkeypatch):
    monkeypatch.setenv("IP_HASH_SALT", "test-salt")
    service._INDEX_CACHE.clear()


def embed_ok(_text):
    return [1.0, 0.0]


def embed_fail(_text):
    raise TimeoutError("cloudflare down")


def test_normalize_and_redact():
    assert privacy.normalize_query("  The   HOTEL\nNotes ") == "the hotel notes"
    text = "mail me at person@example.com or +91 98765 43210 key sk-abcdefghijklmnop"
    out = privacy.redact(text)
    assert "person@example.com" not in out
    assert "98765" not in out
    assert "sk-abcdefghijklmnop" not in out
    assert "[email]" in out and "[phone]" in out and "[key]" in out
    assert privacy.redact("a film from 1999 about 2 brothers") == "a film from 1999 about 2 brothers"


def test_ip_hash_changes_by_day_and_hides_ip():
    a = privacy.hash_ip("203.0.113.9", "salt", "2026-12-30")
    b = privacy.hash_ip("203.0.113.9", "salt", "2026-12-31")
    assert a != b
    assert "203.0.113.9" not in a
    assert privacy.client_ip(HEADERS) == "203.0.113.9"


def test_search_hybrid_logs_one_row(tmp_path):
    store = make_store(tmp_path)
    tracer = FakeTracer()
    status, body = service.run_search(
        store, {"query": "notes on his body memories", "visitor_id": "v1"}, HEADERS, embed_ok, tracer
    )
    assert status == 200
    assert body["mode"] == "hybrid"
    assert 1 <= len(body["results"]) <= 5
    assert body["results"][0]["wikipedia_url"].startswith("https://en.wikipedia.org/")
    assert len(store.searches) == 1
    row = next(iter(store.searches.values()))
    assert row["query_text"] == "notes on his body memories"
    assert row["ip_hash"] != "203.0.113.9"
    assert len(tracer.calls) == 1


def test_embedding_failure_falls_back_to_bm25_and_is_not_cached(tmp_path):
    store = make_store(tmp_path)
    status, body = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_fail)
    assert status == 200
    assert body["mode"] == "bm25"
    assert body["results"][0]["title"] in {"Bear Tales", "Honey Heist"}
    assert store.cache == {}
    row = next(iter(store.searches.values()))
    assert row["fallback"] == "bm25"


def test_vector_failure_falls_back(tmp_path):
    store = make_store(tmp_path)
    store.fail_vectors = True
    _, body = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_ok)
    assert body["mode"] == "bm25"


def test_cache_hit_on_normalized_query(tmp_path):
    store = make_store(tmp_path)
    calls = []

    def embed(text):
        calls.append(text)
        return [1.0, 0.0]

    _, first = service.run_search(store, {"query": "Bear   Honey", "visitor_id": "v1"}, HEADERS, embed)
    _, second = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed)
    assert first["cache_hit"] is False
    assert second["cache_hit"] is True
    assert [r["id"] for r in first["results"]] == [r["id"] for r in second["results"]]
    assert len(calls) == 1
    assert len(store.searches) == 2
    assert service.CACHE_TTL == timedelta(days=7)


def test_opt_out_does_not_store_query_text(tmp_path):
    store = make_store(tmp_path)
    service.run_search(store, {"query": "bear honey", "visitor_id": "v1", "opt_out": True}, HEADERS, embed_ok)
    row = next(iter(store.searches.values()))
    assert row["query_text"] is None
    assert row["text_logging_opt_out"] is True


def test_logged_query_is_redacted(tmp_path):
    store = make_store(tmp_path)
    service.run_search(store, {"query": "bear honey person@example.com", "visitor_id": "v1"}, HEADERS, embed_ok)
    row = next(iter(store.searches.values()))
    assert "person@example.com" not in row["query_text"]


def test_rate_limit_per_minute(tmp_path):
    store = make_store(tmp_path)
    for i in range(service.PER_MINUTE):
        status, _ = service.run_search(store, {"query": f"bear {i}", "visitor_id": "v1"}, HEADERS, embed_ok)
        assert status == 200
    with pytest.raises(service.ApiError) as err:
        service.run_search(store, {"query": "bear again", "visitor_id": "v1"}, HEADERS, embed_ok)
    assert err.value.status == 429


def test_query_validation(tmp_path):
    store = make_store(tmp_path)
    with pytest.raises(service.ApiError) as err:
        service.run_search(store, {"query": "   "}, HEADERS, embed_ok)
    assert err.value.status == 400
    with pytest.raises(service.ApiError) as err:
        service.run_search(store, {"query": "x" * 601}, HEADERS, embed_ok)
    assert err.value.status == 400


def test_tracing_failure_does_not_break_search(tmp_path):
    store = make_store(tmp_path)
    status, body = service.run_search(
        store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_ok, FakeTracer(fail=True)
    )
    assert status == 200
    assert body["results"]


def test_feedback_kinds(tmp_path):
    store = make_store(tmp_path)
    _, body = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_ok)
    sid = body["search_id"]
    movie = body["results"][0]["id"]
    assert service.run_feedback(store, {"search_id": sid, "kind": "this_is_the_one", "movie_id": movie})[0] == 200
    assert service.run_feedback(store, {"search_id": sid, "kind": "none_of_these"})[0] == 200
    status, out = service.run_feedback(
        store, {"search_id": sid, "kind": "picked_movie", "picked_title": "Bear Tales"}
    )
    assert status == 200
    assert out["matches"][0]["title"] == "Bear Tales"
    assert [f["kind"] for f in store.feedback] == ["this_is_the_one", "none_of_these", "picked_movie"]
    with pytest.raises(service.ApiError):
        service.run_feedback(store, {"search_id": sid, "kind": "maybe"})
    with pytest.raises(service.ApiError) as err:
        service.run_feedback(store, {"search_id": str(uuid.uuid4()), "kind": "none_of_these"})
    assert err.value.status == 404


def test_migration_is_schema_qualified():
    sql = (ROOT / "supabase" / "migrations" / "0001_bingo_schema.sql").read_text()
    for table in ["movies", "movie_chunks", "searches", "feedback", "cache", "usage_counters", "eval_cases", "labels"]:
        assert f"bingo.{table}" in sql
    assert "extensions.halfvec(1024)" in sql
    assert "ENABLE ROW LEVEL SECURITY" in sql
    assert "CREATE SCHEMA" not in sql
    assert "public." not in sql
    assert "match_movies" in sql


def test_ui_copy_has_privacy_and_attribution():
    page = (ROOT / "app" / "page.tsx").read_text()
    assert "saved anonymously for 30 days" in page
    assert "do not enter personal details" in page.lower()
    assert "Do not save the text of my searches" in page
    assert "CC BY-SA 4.0" in page
    assert "This is the one" in page
    assert "None of these" in page
    assert "\u2014" not in page
    assert "—" not in page


def test_candidate_ids_are_logged_and_kept_on_cache_hits(tmp_path):
    store = make_store(tmp_path)
    _, first = service.run_search(
        store, {"query": "notes on his body memories", "visitor_id": "v1"}, HEADERS, embed_ok
    )
    assert first["cache_hit"] is False
    assert "bm25_ids" not in first
    assert "vector_ids" not in first
    rows = list(store.searches.values())
    assert len(rows) == 1
    assert rows[0]["bm25_ids"]
    assert rows[0]["vector_ids"]
    cached = next(iter(store.cache.values()))["value"]
    assert cached["bm25_ids"] == rows[0]["bm25_ids"]
    assert cached["vector_ids"] == rows[0]["vector_ids"]

    _, second = service.run_search(
        store, {"query": "notes on his body memories", "visitor_id": "v2"}, HEADERS, embed_ok
    )
    assert second["cache_hit"] is True
    rows = list(store.searches.values())
    assert len(rows) == 2
    hit = next(r for r in rows if r["cache_hit"])
    miss = next(r for r in rows if not r["cache_hit"])
    assert hit["bm25_ids"] == miss["bm25_ids"]
    assert hit["vector_ids"] == miss["vector_ids"]
    assert hit["bm25_ids"]
    assert hit["vector_ids"]


def test_bm25_fallback_logs_bm25_candidates_and_no_vector_candidates(tmp_path):
    store = make_store(tmp_path)
    _, body = service.run_search(store, {"query": "bear honey", "visitor_id": "v1"}, HEADERS, embed_fail)
    assert body["mode"] == "bm25"
    row = next(iter(store.searches.values()))
    assert row["bm25_ids"]
    assert row["vector_ids"] == []


def test_wsgi_routes_search_and_feedback(tmp_path, monkeypatch):
    import io
    from wsgiref.util import setup_testing_defaults

    import wsgi

    store = make_store(tmp_path)
    monkeypatch.setattr(wsgi, "get_store", lambda: store)
    monkeypatch.setattr(wsgi, "get_tracer", lambda: None)
    monkeypatch.setattr(service, "cloudflare_embed_query", embed_ok)

    def call(path, method="POST", payload=None):
        raw = json.dumps(payload or {}).encode()
        environ = {}
        setup_testing_defaults(environ)
        environ["PATH_INFO"] = path
        environ["REQUEST_METHOD"] = method
        environ["CONTENT_LENGTH"] = str(len(raw))
        environ["wsgi.input"] = io.BytesIO(raw)
        environ["HTTP_X_FORWARDED_FOR"] = "203.0.113.9"
        captured = {}

        def start_response(status, headers):
            captured["status"] = status
            captured["headers"] = headers

        body = b"".join(wsgi.app(environ, start_response))
        return captured["status"], json.loads(body.decode())

    status, body = call("/api/search", payload={"query": "bear honey", "visitor_id": "v1"})
    assert status.startswith("200")
    assert body["results"]
    status, body = call("/api/search", method="GET")
    assert status.startswith("405")
    search_id = next(iter(store.searches))
    status, body = call("/api/feedback", payload={"search_id": search_id, "kind": "none_of_these"})
    assert status.startswith("200")
    assert len(store.feedback) == 1
    status, body = call("/api/unknown", payload={})
    assert status.startswith("404")
