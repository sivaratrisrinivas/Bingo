#!/usr/bin/env python3
"""Pull-request CI retrieval eval gate on the dev set (130 cases; never the frozen test set).

Checks Recall@5 and MRR@10 against eval/ci/dev_baseline.json and exits non-zero if either
drops by more than 3 percentage points (0.03).

Quota safety:
- Uses committed cached query embeddings in eval/ci/dev_query_embeddings.json.gz keyed by
  sha256(model + "\n" + query).
- Makes live Cloudflare Workers AI embedding calls ONLY for queries not present in the cache.
- Never silently passes when a live embedding call is required and Cloudflare fails or lacks keys.

Sources:
- --source db: read-only Supabase retrieval via ReadOnlyStore (bingo.artifacts BM25 + pgvector).
- --source traces: deterministic fusion over committed eval/m2/work/traces_dev.jsonl candidates
  using the app's live cli/lib/rrf.py fusion logic.
- --source auto: uses db when SUPABASE_DB_URL is set, otherwise traces.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "cli"))
sys.path.insert(0, str(ROOT / "eval" / "m2"))

from lib.rrf import (
    FUSION_EQUAL,
    fusion_mode,
    rrf_combine_search_results,
    semantic_weight,
    weighted_rrf_combine_search_results,
)

EMBED_MODEL = "@cf/baai/bge-m3"
DEFAULT_CASES = ROOT / "eval" / "m2" / "dev.jsonl"
DEFAULT_TRACES = ROOT / "eval" / "m2" / "work" / "traces_dev.jsonl"
DEFAULT_CACHE = HERE / "dev_query_embeddings.json.gz"
DEFAULT_BASELINE = HERE / "dev_baseline.json"
MIN_CASES = 101


def embed_cache_key(model: str, query: str) -> str:
    return hashlib.sha256(f"{model}\n{query}".encode()).hexdigest()


def load_cases(path: Path) -> list[dict]:
    name = path.name.lower()
    if "test" in name or "frozen" in name:
        raise ValueError(f"Refusing to run CI gate on frozen/test split: {path}")
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for c in cases:
        if str(c.get("split", "")).lower() == "test":
            raise ValueError("Refusing to run CI gate on cases with split=test")
    if len(cases) < MIN_CASES:
        raise ValueError(f"CI eval gate requires at least {MIN_CASES} cases, found {len(cases)}")
    return cases


def load_embedding_cache(path: Path, model: str = EMBED_MODEL) -> dict[str, list[float]]:
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("model") != model:
        return {}
    return dict(data.get("vectors") or {})


def cloudflare_embed_batch(texts: list[str], model: str = EMBED_MODEL) -> list[list[float]]:
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account or not token:
        raise RuntimeError("Uncached dev queries require CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN")
    req = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}",
        data=json.dumps({"text": texts}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data.get("success", True):
        raise RuntimeError("Cloudflare embedding call failed")
    return data["result"]["data"]


def resolve_query_embeddings(
    cases: list[dict],
    cache: dict[str, list[float]],
    *,
    model: str = EMBED_MODEL,
    embed_fn=cloudflare_embed_batch,
) -> tuple[dict[str, list[float]], int]:
    """Return {query: vector} and count of live embedding calls made."""
    resolved: dict[str, list[float]] = {}
    missing_queries: list[str] = []
    for c in cases:
        q = c["query"]
        if q in resolved:
            continue
        vec = cache.get(embed_cache_key(model, q))
        if vec is not None:
            resolved[q] = vec
        elif q not in missing_queries:
            missing_queries.append(q)

    live_calls = 0
    if missing_queries:
        for i in range(0, len(missing_queries), 32):
            batch = missing_queries[i : i + 32]
            vecs = embed_fn(batch, model)
            if len(vecs) != len(batch):
                raise RuntimeError("Cloudflare returned unexpected embedding count")
            for q, v in zip(batch, vecs):
                resolved[q] = v
                live_calls += 1
    return resolved, live_calls


def score_rankings(cases: list[dict], rankings: dict[str, list[str]]) -> dict[str, float]:
    answerable = [c for c in cases if c.get("relevant_ids")]
    if not answerable:
        raise ValueError("No answerable cases found")
    hits_5 = 0
    mrr_sum = 0.0
    for c in answerable:
        rel = set(c["relevant_ids"])
        ranked = rankings.get(c["case_id"], [])
        if any(doc_id in rel for doc_id in ranked[:5]):
            hits_5 += 1
        rr = 0.0
        for rank, doc_id in enumerate(ranked[:10], start=1):
            if doc_id in rel:
                rr = 1.0 / rank
                break
        mrr_sum += rr
    n = len(answerable)
    return {
        "n": n,
        "hits@5": hits_5,
        "recall@5": round(hits_5 / n, 4),
        "mrr@10": round(mrr_sum / n, 4),
    }


def evaluate_from_traces(cases: list[dict], traces_path: Path, k: int = 60) -> dict[str, list[str]]:
    by_case: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        if t.get("split") != "dev":
            continue
        by_case[t["case_id"]][t["mode"]] = list(t.get("ranked_ids") or [])

    mode = fusion_mode()
    weight = semantic_weight()
    rankings: dict[str, list[str]] = {}
    for c in cases:
        cid = c["case_id"]
        bm25_ids = by_case[cid].get("bm25", [])
        sem_ids = by_case[cid].get("semantic", [])
        bm25_rows = [{"id": i, "title": "", "score": 1.0 / (r + 1)} for r, i in enumerate(bm25_ids)]
        sem_rows = [{"id": i, "title": "", "score": 1.0 / (r + 1)} for r, i in enumerate(sem_ids)]
        if mode == FUSION_EQUAL:
            fused = rrf_combine_search_results(bm25_rows, sem_rows, k)
        else:
            fused = weighted_rrf_combine_search_results(bm25_rows, sem_rows, k, semantic_weight=weight)
        rankings[cid] = [str(r["id"]) for r in fused]
    return rankings


def evaluate_from_db(cases: list[dict], query_vecs: dict[str, list[float]]) -> dict[str, list[str]]:
    from db_vectors import LiveVectors, ReadOnlyStore
    from index import BM25Index, hybrid_search

    dsn = os.environ.get("SUPABASE_DB_URL", "").strip()
    if not dsn:
        raise RuntimeError("SUPABASE_DB_URL is required for --source db")
    store = ReadOnlyStore(dsn)
    try:
        bm25_bytes = store.load_bm25_bytes()
        if not bm25_bytes:
            raise RuntimeError("No BM25 index artifact found in bingo.artifacts")
        bm25 = BM25Index.from_gzip_bytes(bm25_bytes)
        vectors = LiveVectors(store)
        rankings: dict[str, list[str]] = {}
        for c in cases:
            q = c["query"]
            out = hybrid_search(q, bm25, vectors, lambda _t, v=query_vecs[q]: v, limit=50)
            if out["mode"] != "hybrid":
                raise RuntimeError(f"Live DB retrieval degraded to {out['mode']} on {c['case_id']}")
            rankings[c["case_id"]] = [str(r["id"]) for r in out["results"]]
        return rankings
    finally:
        store.close()


def check_gate(metrics: dict[str, float], baseline: dict) -> list[str]:
    max_drop = float(baseline.get("max_drop", 0.03))
    base_metrics = baseline["metrics"]
    failures: list[str] = []
    for name in ("recall@5", "mrr@10"):
        got = float(metrics[name])
        expected = float(base_metrics[name])
        drop = round(expected - got, 4)
        if drop > max_drop + 1e-9:
            failures.append(f"{name} dropped by {drop:.4f} (got {got:.4f}, baseline {expected:.4f}, max drop {max_drop:.4f})")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bingo PR dev retrieval eval gate")
    parser.add_argument("--source", choices=("auto", "db", "traces"), default="auto")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    source = args.source
    if source == "auto":
        source = "db" if os.environ.get("SUPABASE_DB_URL", "").strip() else "traces"

    cache = load_embedding_cache(args.cache)
    live_embeds = 0
    if source == "db":
        query_vecs, live_embeds = resolve_query_embeddings(cases, cache)
        rankings = evaluate_from_db(cases, query_vecs)
    else:
        # Verify cache coverage in traces mode too so stale/uncached query edits are visible.
        missing = [c["query"] for c in cases if embed_cache_key(EMBED_MODEL, c["query"]) not in cache]
        if missing and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip():
            _, live_embeds = resolve_query_embeddings(cases, cache)
        rankings = evaluate_from_traces(cases, args.traces)

    metrics = score_rankings(cases, rankings)
    failures = check_gate(metrics, baseline)
    report = {
        "source": source,
        "cases": len(cases),
        "answerable": metrics["n"],
        "live_embedding_calls": live_embeds,
        "metrics": {"recall@5": metrics["recall@5"], "mrr@10": metrics["mrr@10"]},
        "baseline": baseline["metrics"],
        "max_drop": baseline.get("max_drop", 0.03),
        "passed": not failures,
        "failures": failures,
    }
    print(json.dumps(report, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
