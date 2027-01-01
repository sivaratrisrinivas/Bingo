import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in ("api", "ingest", "scripts"):
    sys.path.insert(0, str(ROOT / folder))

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
