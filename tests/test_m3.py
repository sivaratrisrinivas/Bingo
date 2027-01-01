import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval" / "m3"))

from code_checks import (
    check_ids_in_catalog,
    check_no_duplicate_ids,
    check_reason_length,
    check_reason_present,
    check_response_schema,
)


def test_frozen_test_split_unchanged():
    frozen = json.loads((ROOT / "eval" / "m2" / "frozen_test.json").read_text())
    assert hashlib.sha256((ROOT / "eval" / "m2" / "test.jsonl").read_bytes()).hexdigest() == frozen["sha256"]


def test_captain_approval_recorded():
    a = json.loads((ROOT / "eval" / "m3" / "approval.json").read_text())
    assert a["captain_words"] == "i reviewed and they look fine"
    assert a["approval_type"].startswith("whole-set")
    assert a["approved"] == {"dev_cases": 130, "test_cases_required_for_review": 112, "tuples": 42}


def test_explanation_traces_are_dev_only():
    rows = [json.loads(l) for l in (ROOT / "eval" / "m3" / "explanations" / "traces.jsonl").read_text().splitlines()]
    assert rows and all(r["split"] == "dev" and r["case_id"].startswith("m2-dev-") for r in rows)
    dev_ids = {json.loads(l)["case_id"] for l in (ROOT / "eval" / "m2" / "dev.jsonl").read_text().splitlines()}
    assert {r["case_id"] for r in rows} <= dev_ids


def test_validation_set_shape():
    rows = [json.loads(l) for l in (ROOT / "eval" / "m3" / "judge" / "validation_set.jsonl").read_text().splitlines()]
    assert len(rows) == 120
    assert len({r["trace_id"] for r in rows}) == 120
    assert all(r["case_id"].startswith("m2-dev-") for r in rows)
    assert all(r["explanation"].strip() and r["movie_text"].strip() for r in rows)
    # the labeling files must not reveal the prompt variant
    html = (ROOT / "eval" / "m3" / "judge" / "labeling" / "judge_labeling.html").read_text()
    assert "prompt_variant" not in html and "deliberately_weakened" not in html


def test_code_checks():
    assert check_response_schema({"reasons": [{"id": "Q1", "reason": "x"}]})[0]
    assert not check_response_schema({"reasons": [{"id": "Q1"}]})[0]
    assert not check_response_schema([1, 2])[0]
    assert check_ids_in_catalog(["Q1"], {"Q1"})[0]
    assert not check_ids_in_catalog(["Q2"], {"Q1"})[0]
    assert check_no_duplicate_ids(["Q1", "Q2"])[0]
    assert not check_no_duplicate_ids(["Q1", "Q1"])[0]
    assert check_reason_present(" ok ")[0]
    assert not check_reason_present("  ")[0]
    assert check_reason_length("one two three")[0]
    assert not check_reason_length(" ".join(["w"] * 41))[0]
    assert check_reason_length(" ".join(["w"] * 40))[0]


def test_weighted_rrf_weight_zero_is_bm25_order():
    sys.path.insert(0, str(ROOT / "eval" / "m3"))
    from error_analysis import weighted_rrf
    b = ["a", "b", "c"]
    s = ["c", "d", "a"]
    assert weighted_rrf(b, s, ws=0)[:3] == b
    fused = weighted_rrf(b, s, ws=1.0)
    assert fused[0] == "a"
