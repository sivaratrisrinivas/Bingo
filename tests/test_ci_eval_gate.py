"""Tests for the PR CI dev retrieval eval gate."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval" / "ci"))

import run_dev_gate as gate


def test_refuses_frozen_test_split(tmp_path):
    bad = tmp_path / "test.jsonl"
    bad.write_text(json.dumps({"case_id": "t1", "split": "test", "query": "q", "relevant_ids": ["Q1"]}) + "\n")
    with pytest.raises(ValueError, match="Refusing"):
        gate.load_cases(bad)


def test_only_dev_files_are_accepted(tmp_path):
    other = tmp_path / "dev.jsonl"
    other.write_text("")
    with pytest.raises(ValueError, match="only accepts"):
        gate.require_dev_paths(other, gate.DEFAULT_TRACES)
    with pytest.raises(ValueError, match="only accepts"):
        gate.require_dev_paths(gate.DEFAULT_CASES, tmp_path / "traces_dev.jsonl")
    gate.require_dev_paths(gate.DEFAULT_CASES, gate.DEFAULT_TRACES)
    with pytest.raises(SystemExit):
        gate.main(["--source", "auto"])


def test_cache_hit_reads_committed_cache():
    cases = [{"case_id": "c1", "query": "man writes notes on body", "relevant_ids": ["Q1"]}]
    cache = {gate.embed_cache_key(gate.EMBED_MODEL, "man writes notes on body"): [0.1, 0.2]}
    vecs = gate.resolve_query_embeddings(cases, cache)
    assert vecs["man writes notes on body"] == [0.1, 0.2]


def test_missing_cached_query_fails_without_live_call(monkeypatch):
    cases = [
        {"case_id": "c1", "query": "cached query", "relevant_ids": ["Q1"]},
        {"case_id": "c2", "query": "brand new query", "relevant_ids": ["Q2"]},
    ]
    cache = {gate.embed_cache_key(gate.EMBED_MODEL, "cached query"): [1.0, 0.0]}
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "unused")
    with pytest.raises(RuntimeError, match="cache-only"):
        gate.resolve_query_embeddings(cases, cache)
    assert not hasattr(gate, "cloudflare_embed_batch")


def test_changed_trace_query_fails(tmp_path):
    traces = tmp_path / "traces_dev.jsonl"
    traces.write_text(
        json.dumps({"case_id": "c1", "split": "dev", "mode": "bm25", "query": "old text"}) + "\n"
        + json.dumps({"case_id": "c2", "split": "dev", "mode": "bm25", "query": "same"}) + "\n"
    )
    gate.check_trace_queries([{"case_id": "c2", "query": "same"}], traces)
    with pytest.raises(RuntimeError, match="differ from the saved trace query"):
        gate.check_trace_queries([{"case_id": "c1", "query": "new text"}], traces)
    with pytest.raises(RuntimeError, match="missing from the saved traces"):
        gate.check_trace_queries([{"case_id": "c3", "query": "x"}], traces)


def test_db_source_fails_without_database_url(monkeypatch):
    monkeypatch.delenv("SUPABASE_DB_URL", raising=False)
    with pytest.raises(RuntimeError, match="SUPABASE_DB_URL"):
        gate.main(["--source", "db"])


def test_gate_fails_when_drop_exceeds_3_points():
    baseline = {"max_drop": 0.03, "metrics": {"recall@5": 0.8833, "mrr@10": 0.7723}}
    assert gate.check_gate({"recall@5": 0.86, "mrr@10": 0.75}, baseline) == []
    failures = gate.check_gate({"recall@5": 0.84, "mrr@10": 0.7723}, baseline)
    assert len(failures) == 1
    assert "recall@5" in failures[0]


def test_real_dev_gate_passes_on_traces():
    rc = gate.main(["--source", "traces"])
    assert rc == 0
