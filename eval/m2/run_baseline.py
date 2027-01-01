#!/usr/bin/env python3
"""M2 baseline retrieval eval: BM25, hosted semantic, and hosted hybrid RRF.

Uses the same search code as the deployed app (api/index.py): the BM25 index built offline,
exact cosine search over chunk vectors with a film scored by its best chunk, and RRF with
k=60 over the top 50 from each retriever.

Metrics (plan, Eval design section 4), over answerable cases only:
  recall@k = labeled relevant films in the top k / all labeled relevant films, k = 5, 20, 50
  MRR@10   = mean of 1/rank of the first relevant film, 0 if none is in the top 10
Unsupported cases are run and their traces saved, but the app has no "not sure" decision yet,
so no abstention rate is reported.

Semantic and hybrid need chunk embeddings from Cloudflare Workers AI (@cf/baai/bge-m3) and a
query embedding for each case. Chunk embeddings are read from DATA/embeddings_state.json, the
file ingest writes. Query embeddings are cached in WORK/query_embeddings.json. If either is
missing, those modes are reported as not run, with the reason. Nothing is faked.

Examples:
  python eval/m2/run_baseline.py --split dev --modes bm25
  python eval/m2/run_baseline.py --split dev --modes bm25,semantic,hybrid
  python eval/m2/run_baseline.py --split test --modes bm25 --allow-frozen-test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(HERE))

from common import DATA, WORK, load_jsonl
from index import BM25Index, InMemoryVectorSearch
from lib.rrf import rrf_combine_search_results

EMBED_MODEL = "@cf/baai/bge-m3"
DEPTH = 50
KS = (5, 20, 50)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_chunk_vectors() -> tuple[list[dict] | None, str]:
    state_path = DATA / "embeddings_state.json"
    if not state_path.exists():
        return None, f"no chunk embeddings: {state_path} does not exist"
    state = json.loads(state_path.read_text())
    if state.get("model") != EMBED_MODEL:
        return None, f"chunk embeddings use model {state.get('model')}, expected {EMBED_MODEL}"
    chunks = load_jsonl(DATA / "chunks.jsonl")
    known = state.get("chunks", {})
    out, missing, stale = [], 0, 0
    for c in chunks:
        e = known.get(c["chunk_id"])
        if not e:
            missing += 1
            continue
        if e.get("content_hash") != c["content_hash"]:
            stale += 1
            continue
        out.append({"qid": c["qid"], "chunk_id": c["chunk_id"], "vector": e["vector"]})
    if missing or stale:
        return None, f"chunk embeddings incomplete: {missing} missing, {stale} stale, {len(out)} of {len(chunks)} usable"
    return out, f"{len(out)} chunk embeddings"


def cloudflare_embed(texts: list[str]) -> list[list[float]]:
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN is not set")
    req = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{EMBED_MODEL}",
        data=json.dumps({"text": texts}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    if not data.get("success", True):
        raise RuntimeError("Cloudflare returned an error")
    return data["result"]["data"]


def query_vectors(queries: list[str], allow_calls: bool) -> tuple[dict[str, list[float]] | None, str]:
    cache_path = WORK / "query_embeddings.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {"model": EMBED_MODEL, "vectors": {}}
    vecs = cache["vectors"] if cache.get("model") == EMBED_MODEL else {}
    todo = sorted({q for q in queries if q not in vecs})
    if todo and not allow_calls:
        return None, f"{len(todo)} query embeddings missing and --embed-queries not given"
    try:
        for i in range(0, len(todo), 50):
            batch = todo[i : i + 50]
            for q, v in zip(batch, cloudflare_embed(batch)):
                vecs[q] = v
            cache_path.write_text(json.dumps({"model": EMBED_MODEL, "vectors": vecs}))
    except Exception as e:  # noqa: BLE001
        return None, f"query embedding failed: {type(e).__name__}: {e}"
    return vecs, f"{len(queries)} query embeddings available"


def rank_of_first(ranked: list[str], relevant: set[str]) -> int | None:
    for i, qid in enumerate(ranked, 1):
        if qid in relevant:
            return i
    return None


def score_case(ranked: list[str], relevant: set[str]) -> dict:
    out = {}
    for k in KS:
        out[f"recall@{k}"] = len(set(ranked[:k]) & relevant) / len(relevant) if relevant else None
    r = rank_of_first(ranked[:10], relevant)
    out["rr@10_rank"] = r
    out["mrr@10"] = 1 / r if r else 0.0
    return out


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def aggregate(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    out = {"n": len(ans)}
    for k in KS:
        out[f"recall@{k}"] = round(mean([r[f"recall@{k}"] for r in ans]), 4)
    out["mrr@10"] = round(mean([r["mrr@10"] for r in ans]), 4)
    out["hits"] = {f"recall@{k}": sum(1 for r in ans if r[f"recall@{k}"] > 0) for k in KS}
    out["hits"]["mrr@10"] = sum(1 for r in ans if r["rr@10_rank"])
    return out


SLICES = ["clue", "error", "style", "popularity", "region", "language", "adversarial"]


def slices(rows: list[dict]) -> dict:
    out = {}
    for key in SLICES:
        groups = defaultdict(list)
        for r in rows:
            if r["answerable"]:
                groups[str(r.get(key))].append(r)
        out[key] = {g: aggregate(v) for g, v in sorted(groups.items())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--modes", default="bm25")
    ap.add_argument("--index", default=str(DATA / "bm25_index.json.gz"))
    ap.add_argument("--embed-queries", action="store_true", help="allow Cloudflare calls for missing query embeddings")
    ap.add_argument("--allow-frozen-test", action="store_true", help="confirm this run on the frozen test split is intended")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cases_path = HERE / f"{args.split}.jsonl"
    if args.split == "test":
        frozen = json.loads((HERE / "frozen_test.json").read_text())
        if frozen["sha256"] != sha256(cases_path):
            print("test.jsonl does not match the frozen hash")
            return 1
        if not args.allow_frozen_test:
            print("The test split is frozen. Pass --allow-frozen-test to run it.")
            return 1
    cases = load_jsonl(cases_path)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    t0 = time.time()
    bm25 = BM25Index.from_json_gz(args.index)
    load_s = time.time() - t0

    vectors = None
    qvecs = None
    notes = {}
    if "semantic" in modes or "hybrid" in modes:
        chunks, notes["chunk_embeddings"] = load_chunk_vectors()
        if chunks is not None:
            qvecs, notes["query_embeddings"] = query_vectors([c["query"] for c in cases], args.embed_queries)
        if chunks is None or qvecs is None:
            vectors = None
        else:
            movies = {qid: m for qid, m in bm25.movies.items()}
            vectors = InMemoryVectorSearch(chunks, movies)

    results = {"split": args.split, "cases_file": str(cases_path.relative_to(ROOT)),
               "cases_sha256": sha256(cases_path), "index": args.index, "index_load_seconds": round(load_s, 2),
               "depth": DEPTH, "modes": {}, "notes": notes}
    traces = []
    for mode in modes:
        if mode in ("semantic", "hybrid") and vectors is None:
            reason = notes.get("chunk_embeddings") if "chunk_embeddings" in notes else "not available"
            if notes.get("query_embeddings") and vectors is None and "incomplete" not in reason and "no chunk" not in reason:
                reason = notes["query_embeddings"]
            results["modes"][mode] = {"status": "not run", "reason": reason}
            continue
        rows = []
        t1 = time.time()
        for c in cases:
            bm25_ids = [r["id"] for r in bm25.search(c["query"], DEPTH)]
            if mode == "bm25":
                ranked = bm25_ids
                vector_ids: list[str] = []
            else:
                vector_ids = [r["id"] for r in vectors.search(qvecs[c["query"]], DEPTH)]
                if mode == "semantic":
                    ranked = vector_ids
                else:
                    fused = rrf_combine_search_results(
                        [{"id": i, "title": ""} for i in bm25_ids],
                        [{"id": i, "title": ""} for i in vector_ids])
                    ranked = [r["id"] for r in fused]
            relevant = set(c["relevant_ids"])
            row = {"case_id": c["case_id"], "answerable": c["answerable"],
                   **{k: c.get(k) for k in SLICES}}
            if c["answerable"]:
                row.update(score_case(ranked, relevant))
            rows.append(row)
            traces.append({"case_id": c["case_id"], "split": args.split, "mode": mode, "query": c["query"],
                           "relevant_ids": c["relevant_ids"], "ranked_ids": ranked[:DEPTH],
                           "bm25_ids": bm25_ids, "vector_ids": vector_ids,
                           "rank_of_first_relevant": rank_of_first(ranked, relevant) if relevant else None})
        results["modes"][mode] = {"status": "run", "seconds": round(time.time() - t1, 2),
                                  "overall": aggregate(rows), "slices": slices(rows),
                                  "unsupported_cases_run": sum(1 for r in rows if not r["answerable"])}

    out = Path(args.out) if args.out else HERE / "results" / f"baseline_{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    trace_path = WORK / f"traces_{args.split}.jsonl"
    with open(trace_path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    for mode, r in results["modes"].items():
        if r["status"] == "run":
            o = r["overall"]
            print(f"{args.split} {mode}: n={o['n']} recall@5={o['recall@5']} recall@20={o['recall@20']} "
                  f"recall@50={o['recall@50']} mrr@10={o['mrr@10']}")
        else:
            print(f"{args.split} {mode}: not run ({r['reason']})")
    print("wrote", out, "and", trace_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
