import gzip
import json
import sys
from pathlib import Path

import pytest
from lib.keyword_search import InvertedIndex
from lib.rrf import rrf_combine_search_results, rrf_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

import index as api_index
from index import BM25Index, InMemoryVectorSearch, hybrid_search

# Same fixture films as tests/test_search.py, in the old {id, title, description} shape.
MOVIES = [
    {"id": 1, "title": "Bear Tales", "description": "A brown bear steals honey from a village."},
    {"id": 2, "title": "Space Run", "description": "Astronauts race to fix a broken station."},
    {"id": 3, "title": "Zombie Town", "description": "A zombie apocalypse hits a quiet town."},
    {"id": 4, "title": "Honey Heist", "description": "Thieves plan to steal honey, then a bear shows up."},
    {"id": 5, "title": "Quiet Night", "description": "Nothing happens at all."},
]

FIXTURE_QUERIES = [
    "bear honey",
    "zombie apocalypse",
    "quiet",
    "nothing here xyz",
    "",
    "bear",
    "honey",
    "space station astronauts",
    "town",
    "The Bears are RUNNING!",
    "post-war",
    "thieves",
]


@pytest.fixture
def old_index():
    idx = InvertedIndex()
    for m in MOVIES:
        idx.docmap[m["id"]] = m
        idx._InvertedIndex__add_document(m["id"], f"{m['title']} {m['description']}")
    return idx


@pytest.fixture
def new_index():
    return BM25Index.build(MOVIES)


def old_without_padding(old_index, query, limit):
    return [(r["id"], r["score"]) for r in old_index.bm25_search(query, limit) if r["score"] > 0]


def test_old_code_pads_with_zero_scores(old_index):
    raw = old_index.bm25_search("zombie", 5)
    assert len(raw) == 5
    assert any(r["score"] == 0 for r in raw)


@pytest.mark.parametrize("query", FIXTURE_QUERIES)
@pytest.mark.parametrize("limit", [1, 3, 5, 50])
def test_bm25_parity_with_old_code_without_padding(old_index, new_index, query, limit):
    expected = old_without_padding(old_index, query, max(limit, len(MOVIES)))[:limit]
    got = [(r["id"], r["score"]) for r in new_index.search(query, limit)]
    assert got == expected
    assert all(score > 0 for _, score in got)


def test_bm25_parity_on_corpus_when_available():
    path = ROOT / "data" / "movies.json"
    if not path.exists():
        pytest.skip("legacy corpus data/movies.json not downloaded")
    movies = json.loads(path.read_text())["movies"]
    old = InvertedIndex()
    for m in movies:
        old.docmap[m["id"]] = m
        old._InvertedIndex__add_document(m["id"], f"{m['title']} {m['description']}")
    new = BM25Index.build(movies)
    queries = ["dinosaur park", "time travel", "love story in paris", "robot", "the", "xyzzy qqq", "space"]
    golden = ROOT / "eval" / "fixtures" / "golden_dataset.json"
    if golden.exists():
        data = json.loads(golden.read_text())
        items = data.get("test_cases", data if isinstance(data, list) else [])
        queries += [c["query"] for c in items if isinstance(c, dict) and "query" in c]
    checked = 0
    for q in queries:
        expected = old_without_padding(old, q, len(movies))[:50]
        got = [(r["id"], r["score"]) for r in new.search(q, 50)]
        assert got == expected, q
        checked += 1
    assert checked == len(queries)


def test_bm25_drops_padding_entirely(new_index):
    results = new_index.search("zombie", 50)
    assert [r["id"] for r in results] == [3]


def test_index_round_trip(new_index, tmp_path):
    path = tmp_path / "bm25.json.gz"
    new_index.to_json_gz(path)
    loaded = BM25Index.from_json_gz(path)
    for q in FIXTURE_QUERIES:
        assert [(r["id"], r["score"]) for r in loaded.search(q, 50)] == [
            (r["id"], r["score"]) for r in new_index.search(q, 50)
        ]
    with gzip.open(path, "rt") as f:
        assert json.load(f)["format"] == api_index.INDEX_FORMAT_VERSION


def test_hybrid_falls_back_to_bm25_without_vectors(new_index):
    out = hybrid_search("bear honey", new_index, limit=5)
    assert out["mode"] == "bm25"
    assert [r["id"] for r in out["results"]] == [r["id"] for r in new_index.search("bear honey", 5)]


def test_hybrid_falls_back_when_embedding_fails(new_index):
    def broken(_):
        raise TimeoutError("embedding provider down")

    vectors = InMemoryVectorSearch([], {})
    out = hybrid_search("bear honey", new_index, vectors, broken, limit=5)
    assert out["mode"] == "bm25"
    assert out["vector_error"] == "TimeoutError"
    assert [r["id"] for r in out["results"]] == [r["id"] for r in new_index.search("bear honey", 5)]


def test_hybrid_fuses_with_rrf_k_60(new_index, monkeypatch):
    monkeypatch.setenv("BINGO_FUSION", "equal_rrf")
    # Query vector close to film 5, which BM25 does not match for "bear honey".
    chunks = [
        {"qid": 1, "vector": [1.0, 0.0, 0.0]},
        {"qid": 5, "vector": [0.0, 1.0, 0.0]},
        {"qid": 5, "vector": [0.0, 0.9, 0.1]},
        {"qid": 2, "vector": [0.0, 0.0, 1.0]},
    ]
    movies = {m["id"]: m for m in MOVIES}
    vectors = InMemoryVectorSearch(chunks, movies)
    out = hybrid_search("bear honey", new_index, vectors, lambda q: [0.0, 1.0, 0.0], limit=5)
    assert out["mode"] == "hybrid"
    bm25 = new_index.search("bear honey", 50)
    vec = vectors.search([0.0, 1.0, 0.0], 50)
    expected = rrf_combine_search_results(bm25, vec, 60)[:5]
    assert [r["id"] for r in out["results"]] == [r["id"] for r in expected]
    assert out["results"][0]["id"] == 5 or out["results"][0]["id"] in {r["id"] for r in bm25}
    five = next(r for r in out["results"] if r["id"] == 5)
    assert five["metadata"]["semantic_rank"] == 1
    assert five["score"] == pytest.approx(rrf_score(1, 60), abs=1e-3)


def test_hybrid_uses_top_50_candidates(new_index, monkeypatch):
    seen = {}
    original = new_index.search

    def spy(query, limit=50):
        seen["bm25"] = limit
        return original(query, limit)

    monkeypatch.setattr(new_index, "search", spy)

    class V:
        def search(self, qv, limit):
            seen["vec"] = limit
            return []

    hybrid_search("bear", new_index, V(), lambda q: [1.0])
    assert seen == {"bm25": 50, "vec": 50}


def test_search_package_does_not_import_torch():
    import subprocess

    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'api')!r}); import index; "
        "bad = [m for m in ('torch', 'sentence_transformers') if m in sys.modules]; "
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
