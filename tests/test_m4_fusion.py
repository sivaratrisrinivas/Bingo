import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "cli"))

from index import BM25Index, InMemoryVectorSearch, hybrid_search  # noqa: E402
from lib.rrf import fusion_mode, weighted_rrf_combine_search_results  # noqa: E402
import service  # noqa: E402

MOVIES = [
    {"id": i, "title": t, "description": d}
    for i, (t, d) in enumerate([
        ("Bear Story", "a bear looks for honey in the forest"),
        ("Honey Bees", "bees make honey and bears steal it"),
        ("Ocean", "a diver explores the deep ocean"),
        ("Space", "astronauts travel to mars"),
        ("Desert", "a caravan crosses the desert at night"),
        ("Forest Bear", "bear honey forest honey bear"),
    ], 1)
]


def test_fusion_mode_default_and_values(monkeypatch):
    monkeypatch.delenv("BINGO_FUSION", raising=False)
    assert fusion_mode() == "weighted_rrf"
    monkeypatch.setenv("BINGO_FUSION", "equal_rrf")
    assert fusion_mode() == "equal_rrf"
    monkeypatch.setenv("BINGO_FUSION", "nonsense")
    assert fusion_mode() == "weighted_rrf"


def test_weighted_rrf_scores_and_unrounded_order():
    b = [{"id": "a", "title": ""}, {"id": "b", "title": ""}, {"id": "c", "title": ""}]
    s = [{"id": "c", "title": ""}, {"id": "d", "title": ""}, {"id": "a", "title": ""}]
    out = weighted_rrf_combine_search_results(b, s, 60, semantic_weight=0.1)
    by = {r["id"]: r for r in out}
    assert by["a"]["score"] == pytest.approx(1 / 61 + 0.1 / 63, abs=1e-6)
    assert by["d"]["score"] == pytest.approx(0.1 / 62, abs=1e-6)
    assert [r["id"] for r in out][0] == "a"
    # semantic weight 0 keeps BM25 order
    zero = weighted_rrf_combine_search_results(b, s, 60, semantic_weight=0.0)
    assert [r["id"] for r in zero][:3] == ["a", "b", "c"]


def test_weighted_rrf_does_not_tie_on_rounding():
    # a is BM25 rank 1 only; b is BM25 rank 4 and semantic rank 1.
    # equal RRF rounded to 3 decimals ties them; weighted unrounded scores differ.
    b = [{"id": x, "title": ""} for x in ["a", "x", "y", "b"]]
    s = [{"id": x, "title": ""} for x in ["b", "p", "q"]]
    out = weighted_rrf_combine_search_results(b, s, 60, semantic_weight=1.0)
    ids = [r["id"] for r in out]
    assert ids.index("b") < ids.index("a")  # 1/64 + 1/61 > 1/61


def test_hybrid_default_is_weighted(monkeypatch):
    monkeypatch.delenv("BINGO_FUSION", raising=False)
    idx = BM25Index.build(MOVIES)
    chunks = [{"qid": 5, "vector": [0.0, 1.0]}, {"qid": 3, "vector": [1.0, 0.0]}]
    vectors = InMemoryVectorSearch(chunks, {m["id"]: m for m in MOVIES})
    out = hybrid_search("bear honey", idx, vectors, lambda q: [0.0, 1.0], limit=5)
    assert out["fusion"] == "weighted_rrf"
    bm25 = idx.search("bear honey", 50)
    vec = vectors.search([0.0, 1.0], 50)
    expected = weighted_rrf_combine_search_results(bm25, vec, 60, semantic_weight=0.1)
    assert [r["id"] for r in out["results"]] == [r["id"] for r in expected][:5]
    old = hybrid_search("bear honey", idx, vectors, lambda q: [0.0, 1.0], limit=5, fusion="equal_rrf")
    assert old["fusion"] == "equal_rrf"


def test_cache_context_includes_fusion(monkeypatch):
    monkeypatch.delenv("BINGO_FUSION", raising=False)
    weighted = service.cache_context()
    monkeypatch.setenv("BINGO_FUSION", "equal_rrf")
    equal = service.cache_context()
    assert weighted != equal
    assert "weighted_rrf" in weighted and "equal_rrf" in equal
    assert service.cache_key("q", "v1") != ""
    monkeypatch.setenv("BINGO_FUSION", "weighted_rrf")
    monkeypatch.setenv("BINGO_SEMANTIC_WEIGHT", "0.2")
    assert service.cache_context() != weighted
