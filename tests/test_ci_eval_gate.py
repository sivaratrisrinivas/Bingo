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


def test_cache_hit_makes_zero_live_calls():
    cases = [{"case_id": "c1", "query": "man writes notes on body", "relevant_ids": ["Q1"]}]
    cache = {gate.embed_cache_key(gate.EMBED_MODEL, "man writes notes on body"): [0.1, 0.2]}
    called = []

    def fail_if_called(texts, model):
        called.extend(texts)
        return [[0.0, 0.0] for _ in texts]

    vecs, live = gate.resolve_query_embeddings(cases, cache, embed_fn=fail_if_called)
    assert live == 0
    assert called == []
    assert vecs["man writes notes on body"] == [0.1, 0.2]


def test_only_changed_queries_call_live_embeddings():
    cases = [
        {"case_id": "c1", "query": "cached query", "relevant_ids": ["Q1"]},
        {"case_id": "c2", "query": "brand new query", "relevant_ids": ["Q2"]},
    ]
    cache = {gate.embed_cache_key(gate.EMBED_MODEL, "cached query"): [1.0, 0.0]}
    called = []

    def fake_embed(texts, model):
        called.extend(texts)
        return [[0.0, 1.0] for _ in texts]

    vecs, live = gate.resolve_query_embeddings(cases, cache, embed_fn=fake_embed)
    assert live == 1
    assert called == ["brand new query"]
    assert vecs["brand new query"] == [0.0, 1.0]


def test_gate_fails_when_drop_exceeds_3_points():
    baseline = {"max_drop": 0.03, "metrics": {"recall@5": 0.8833, "mrr@10": 0.7723}}
    assert gate.check_gate({"recall@5": 0.86, "mrr@10": 0.75}, baseline) == []
    failures = gate.check_gate({"recall@5": 0.84, "mrr@10": 0.7723}, baseline)
    assert len(failures) == 1
    assert "recall@5" in failures[0]


def test_real_dev_gate_passes_on_traces():
    rc = gate.main(["--source", "traces"])
    assert rc == 0
