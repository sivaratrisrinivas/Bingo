import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner(tmp_path, monkeypatch):
    saved_common = sys.modules.pop("common", None)
    monkeypatch.syspath_prepend(str(ROOT / "eval" / "m2"))
    try:
        spec = importlib.util.spec_from_file_location("m2_run_baseline_test", ROOT / "eval" / "m2" / "run_baseline.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop("common", None)
        if saved_common is not None:
            sys.modules["common"] = saved_common

    case = {"case_id": "c1", "query": "bear in the woods", "answerable": True, "relevant_ids": ["a"]}
    (tmp_path / "dev.jsonl").write_text(json.dumps(case) + "\n")
    index = tmp_path / "index"
    index.write_text("index")
    work = tmp_path / "work"
    work.mkdir()

    class FakeIndex:

        @classmethod
        def from_json_gz(cls, _path):
            index = cls()
            index.movies = {}
            return index

        def search(self, _query, _limit):
            return [
                {"id": "a", "title": "A", "document": "", "score": 2.0},
                {"id": "b", "title": "B", "document": "", "score": 1.0},
            ]

    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "WORK", work)
    monkeypatch.setattr(module, "BM25Index", FakeIndex)
    monkeypatch.setattr(module, "load_chunk_vectors", lambda: ([{"qid": "a", "chunk_id": "a#1", "vector": [1.0, 0.0]},
                                                               {"qid": "b", "chunk_id": "b#1", "vector": [0.6, 0.8]}], ""))
    monkeypatch.setattr(module, "query_vectors", lambda _q, _allow: ({"bear in the woods": [1.0, 0.0]}, ""))
    monkeypatch.setenv("BINGO_FUSION", "weighted_rrf")
    monkeypatch.delenv("BINGO_SEMANTIC_WEIGHT", raising=False)

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["run_baseline.py", "--split", "dev", "--modes", "bm25,semantic,hybrid",
                                          "--index", str(index), *extra])
        return module.main()

    module.run = run
    module.trace_path = work / "traces_dev.jsonl"
    return module


def hybrid_trace(path):
    return next(t for t in map(json.loads, path.read_text().splitlines()) if t["mode"] == "hybrid")


def test_m2_baseline_stays_equal_when_app_uses_weighted(runner, tmp_path):
    runner.trace_path.write_text(json.dumps({"mode": "hybrid", "case_id": "c1"}) + "\n")
    assert runner.run() == 0
    t = hybrid_trace(runner.trace_path)
    assert t["fusion"] == "equal_rrf"
    assert t["semantic_weight"] == 1.0
    assert t["top_score"] == round(2 / 61, 6)
    result = json.loads((tmp_path / "results" / "baseline_dev.json").read_text())
    assert result["fusion"] == "equal_rrf"


@pytest.mark.parametrize("legacy", [True, False])
def test_rerun_refuses_to_overwrite_traces_with_different_fusion(runner, tmp_path, legacy):
    old = {"mode": "hybrid", "case_id": "c1"}
    if not legacy:
        old.update(fusion="equal_rrf", semantic_weight=1.0)
    original = json.dumps(old) + "\n"
    runner.trace_path.write_text(original)
    out = tmp_path / "weighted.json"
    separate = tmp_path / "weighted.jsonl"
    assert runner.run("--fusion", "weighted_rrf", "--out", str(out), "--traces-out", str(runner.trace_path)) == 1
    assert runner.trace_path.read_text() == original
    assert not out.exists()

    assert runner.run("--fusion", "weighted_rrf", "--out", str(out), "--traces-out", str(separate)) == 0
    t = hybrid_trace(separate)
    assert t["fusion"] == "weighted_rrf"
    assert t["top_score"] == round(1.1 / 61, 6)
    assert runner.trace_path.read_text() == original


def test_run_without_hybrid_keeps_saved_hybrid_traces(runner, monkeypatch):
    original = json.dumps({"mode": "hybrid", "case_id": "c1"}) + "\n"
    runner.trace_path.write_text(original)
    assert runner.trace_conflict(runner.trace_path, "equal_rrf", runs_hybrid=False)
    assert runner.trace_path.read_text() == original


def read(path):
    return json.loads((ROOT / path).read_text())


def test_results_page_and_readme_match_recorded_results():
    data = read("app/results/data.json")
    test = read("eval/m4/results/m4_test_run.json")
    readme = (ROOT / "README.md").read_text()
    for row, key in zip(data["final"], ["bm25", "equal_rrf", "weighted_rrf"], strict=True):
        v = test["systems"][key]["overall"]
        for k in (5, 20, 50):
            assert row[f"r{k}"] == f'{v[f"recall@{k}"]:.4f} ({v[f"hits@{k}"]}/120)'
        assert row["mrr"] == f'{v["mrr@10"]:.4f}'
        assert row["comparison"] == f'{v["comparison_hits@5"]}/{v["comparison_n"]}'
        line = "| " + " | ".join(row[k] for k in ("name", "r5", "r20", "r50", "mrr", "comparison")) + " |"
        assert line in readme

    base = read("eval/m2/results/baseline_dev.json")["modes"]
    for row, key in zip(data["dev"][:3], ["bm25", "semantic", "hybrid"], strict=True):
        v = base[key]["overall"]
        for k in (5, 20, 50):
            assert row[f"r{k}"] == f'{v[f"recall@{k}"]:.4f} ({v["hits"][f"recall@{k}"]}/120)'
        assert row["mrr"] == f'{v["mrr@10"]:.4f}'

    pairs = [test["paired"][p][m] for p in ("weighted_rrf_minus_equal_rrf", "weighted_rrf_minus_bm25")
             for m in ("recall@5", "mrr@10")]
    for shown, d in zip(data["deltas"], pairs, strict=True):
        assert float(shown["diff"]) == pytest.approx(d["diff"])
        lo, hi = shown["ci"].split(" to ")
        assert [float(lo), float(hi)] == pytest.approx(d["ci95"])

    page = (ROOT / "app" / "results" / "page.tsx").read_text()
    assert "Validation of the" in page and "pending" in page
    assert "https://creativecommons.org/licenses/by-sa/4.0/" in page
    assert "/results" in readme
    new_section = readme.split("## Search evaluation", 1)[1].split("\n## Results", 1)[0]
    for text in (page, new_section):
        assert "\u2014" not in text and "\u2013" not in text
