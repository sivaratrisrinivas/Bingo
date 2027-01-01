"""Checks for the M2 eval set: split sizes, frozen test hash, labels and review file."""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M2 = ROOT / "eval" / "m2"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_split_sizes_and_unsupported():
    for split in ("dev", "test"):
        rows = read_jsonl(M2 / f"{split}.jsonl")
        answerable = [r for r in rows if r["answerable"]]
        unsupported = [r for r in rows if not r["answerable"]]
        assert len(rows) > 100
        assert len(answerable) == 120
        assert len(unsupported) == 10
        assert all(len(r["relevant_ids"]) == 1 for r in answerable)
        assert all(r["relevant_ids"] == [] for r in unsupported)
        assert all(r["query"].strip() for r in rows)


def test_split_by_movie_and_unique_ids():
    dev = read_jsonl(M2 / "dev.jsonl")
    test = read_jsonl(M2 / "test.jsonl")
    dev_movies = {r["relevant_ids"][0] for r in dev if r["answerable"]}
    test_movies = {r["relevant_ids"][0] for r in test if r["answerable"]}
    assert not dev_movies & test_movies
    ids = [r["case_id"] for r in dev + test]
    assert len(ids) == len(set(ids))


def test_adversarial_cases_present():
    rows = read_jsonl(M2 / "dev.jsonl") + read_jsonl(M2 / "test.jsonl")
    adv = [r for r in rows if r.get("adversarial")]
    assert len(adv) == 20
    assert all(r["related_ids"] for r in adv)


def test_frozen_test_hash():
    frozen = json.loads((M2 / "frozen_test.json").read_text())
    assert hashlib.sha256((M2 / "test.jsonl").read_bytes()).hexdigest() == frozen["sha256"]


def test_accepted_queries_pass_code_filters():
    import sys
    sys.path.insert(0, str(M2))
    from filter import META
    status = json.loads((M2 / "work" / "filter_status.json").read_text())
    assert len(status) == 240
    assert all(s["accepted"] for s in status.values())
    assert all(s["realism"] >= 4 for s in status.values())
    rows = read_jsonl(M2 / "dev.jsonl") + read_jsonl(M2 / "test.jsonl")
    assert not [r["case_id"] for r in rows if META.search(r["query"])]


def test_review_file_covers_every_case():
    with open(M2 / "review" / "captain_review.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    cases = read_jsonl(M2 / "dev.jsonl") + read_jsonl(M2 / "test.jsonl")
    assert {r["case_id"] for r in rows} == {c["case_id"] for c in cases}
    dev = [r for r in rows if r["split"] == "dev"]
    assert all(r["review"].startswith("yes") for r in dev)
    test_todo = [r for r in rows if r["split"] == "test" and r["review"].startswith("yes")]
    assert len(test_todo) == 70


def test_bm25_baseline_results_match_cases():
    for split in ("dev", "test"):
        res = json.loads((M2 / "results" / f"baseline_{split}.json").read_text())
        digest = hashlib.sha256((M2 / f"{split}.jsonl").read_bytes()).hexdigest()
        assert res["cases_sha256"] == digest
        assert res["modes"]["bm25"]["status"] == "run"
        assert res["modes"]["bm25"]["overall"]["n"] == 120
