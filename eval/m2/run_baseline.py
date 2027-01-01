#!/usr/bin/env python3
"""M2 baseline retrieval eval: BM25, hosted semantic, and hosted hybrid RRF.

Uses the same search code as the deployed app (api/index.py): the BM25 index built offline,
exact cosine search over chunk vectors with a film scored by its best chunk, and RRF with
k=60 over the top 50 from each retriever.

Metrics (plan, Eval design section 4), over answerable cases only:
  recall@k = labeled relevant films in the top k / all labeled relevant films, k = 5, 20, 50
  MRR@10   = mean of 1/rank of the first relevant film, 0 if none is in the top 10
Unsupported cases are run separately from retrieval metrics. The app has no "not sure" decision.
As a proxy, an unsupported case has a confident-looking top result when its top score is at or
above the median top score of answerable dev cases for the same mode.

Semantic and hybrid need chunk embeddings from Cloudflare Workers AI (@cf/baai/bge-m3) and a
query embedding for each case. With --vector-source db, the live database's
bingo.search_with_details function is called through read-only transactions, the same function
the app uses. The default file source reads DATA/embeddings_state.json. Query embeddings are
cached in WORK/query_embeddings.json. If anything is missing, those modes are reported as not
run, with the reason. Nothing is faked.

Examples:
  python eval/m2/run_baseline.py --split dev --modes bm25
  python eval/m2/run_baseline.py --split dev --modes bm25,semantic,hybrid --vector-source db --embed-queries
  python eval/m2/run_baseline.py --split test --modes bm25 --allow-frozen-test
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import hashlib
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(HERE))

from common import DATA, WORK, load_jsonl
from index import BM25Index, InMemoryVectorSearch, hybrid_search
from lib.rrf import FUSION_EQUAL, FUSION_MODES, rrf_combine_search_results, semantic_weight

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


class StaticVectors:
    def __init__(self, results: list[dict]) -> None:
        self.results = results

    def search(self, query_vector, limit: int) -> list[dict]:
        return self.results[:limit]


def score_of(r: dict | None) -> float:
    return float(r["score"]) if r else 0.0


def unsupported_report(cases: list[dict], traces: list[dict], thresholds: dict) -> dict:
    by_id = {c["case_id"]: c for c in cases}
    out = {
        "definition": "A top result is counted as confident-looking when its score is at or above the "
                      "median top score of answerable dev cases for the same mode. This is a proxy; "
                      "the app has no abstention decision.",
        "thresholds_from_dev": thresholds,
        "modes": {},
    }
    for mode, threshold in thresholds.items():
        ts = [t for t in traces if t["mode"] == mode]
        un = [t for t in ts if not by_id[t["case_id"]]["answerable"]]
        an = [t for t in ts if by_id[t["case_id"]]["answerable"]]

        def count(rows: list[dict]) -> dict:
            n = len(rows)
            conf = sum(1 for t in rows if t["top_score"] is not None and t["top_score"] >= threshold)
            return {"n": n, "confident_looking": conf, "rate": round(conf / n, 4) if n else None,
                    "returned_any_result": sum(1 for t in rows if t["ranked_ids"])}

        kinds = defaultdict(list)
        for t in un:
            kinds[by_id[t["case_id"]]["unsupported_kind"]].append(t)
        details = []
        for t in un:
            details.append({"case_id": t["case_id"], "kind": by_id[t["case_id"]]["unsupported_kind"],
                            "top_id": t["ranked_ids"][0] if t["ranked_ids"] else None,
                            "top_score": t["top_score"],
                            "confident_looking": t["top_score"] is not None and t["top_score"] >= threshold})
        out["modes"][mode] = {"threshold": threshold, "unsupported": count(un),
                              "answerable_reference": count(an),
                              "by_kind": {k: count(v) for k, v in sorted(kinds.items())},
                              "cases": details}
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# The M2 baseline measured equal-weight RRF. Traces saved before fusion was labeled used it.
BASELINE_FUSION = FUSION_EQUAL


def fusion_semantic_weight(fusion: str) -> float:
    return 1.0 if fusion == FUSION_EQUAL else semantic_weight()


def hybrid_top_score(top: str, bm25_ids: list[str], vector_ids: list[str], fusion: str) -> float:
    score = 0.0
    if top in bm25_ids:
        score += 1 / (61 + bm25_ids.index(top))
    if top in vector_ids:
        score += fusion_semantic_weight(fusion) / (61 + vector_ids.index(top))
    return round(score, 6)


def trace_conflict(trace_path: Path, fusion: str, runs_hybrid: bool = True) -> str | None:
    """Return a reason if writing would replace saved hybrid traces with a different fusion."""
    if not trace_path.exists():
        return None
    for t in load_jsonl(trace_path):
        if t.get("mode") != "hybrid":
            continue
        old = t.get("fusion", BASELINE_FUSION)
        old_weight = t.get("semantic_weight", 1.0 if old == FUSION_EQUAL else None)
        if not runs_hybrid:
            return f"{trace_path} holds saved hybrid traces, and this run would replace them without hybrid traces."
        if old != fusion or old_weight != fusion_semantic_weight(fusion):
            return (f"{trace_path} holds {old} hybrid traces (semantic weight {old_weight}); "
                    f"this run uses {fusion} (semantic weight {fusion_semantic_weight(fusion)}).")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--modes", default="bm25")
    ap.add_argument("--index", default=str(DATA / "bm25_index.json.gz"))
    ap.add_argument("--vector-source", choices=["file", "db"], default="file")
    ap.add_argument("--db-url-file", default="", help="file containing the database URL; default is SUPABASE_DB_URL")
    ap.add_argument("--workers", type=int, default=4, help="parallel read-only database connections")
    ap.add_argument("--checkpoint", default="", help="optional JSONL file outside the repo to save and resume DB results")
    ap.add_argument("--embed-queries", action="store_true", help="allow Cloudflare calls for missing query embeddings")
    ap.add_argument("--allow-frozen-test", action="store_true", help="confirm this run on the frozen test split is intended")
    ap.add_argument("--record-test-baseline", action="store_true",
                    help="record this as the one baseline run of the frozen test split")
    ap.add_argument("--out", default="")
    ap.add_argument("--fusion", choices=list(FUSION_MODES), default=BASELINE_FUSION,
                    help="hybrid fusion; the M2 baseline uses equal_rrf regardless of BINGO_FUSION")
    ap.add_argument("--traces-out", default="", help="separate JSONL file for traces; default is WORK/traces_{split}.jsonl")
    args = ap.parse_args()

    cases_path = HERE / f"{args.split}.jsonl"
    out = Path(args.out) if args.out else HERE / "results" / f"baseline_{args.split}.json"
    ledger_path = HERE / "results" / "test_baseline_run.json"
    if args.split == "test":
        frozen = json.loads((HERE / "frozen_test.json").read_text())
        if frozen["sha256"] != sha256(cases_path):
            print("test.jsonl does not match the frozen hash")
            return 1
        if not args.allow_frozen_test:
            print("The test split is frozen. Pass --allow-frozen-test to run it.")
            return 1
        if ledger_path.exists() and (not args.out or args.record_test_baseline):
            print("The test baseline is already recorded. Write any other run to a separate --out file.")
            return 1
    elif args.record_test_baseline:
        print("--record-test-baseline is only for --split test")
        return 1
    cases = load_jsonl(cases_path)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in ("bm25", "semantic", "hybrid") for m in modes):
        print("modes must be bm25, semantic or hybrid")
        return 1
    if args.record_test_baseline and set(modes) != {"bm25", "semantic", "hybrid"}:
        print("the recorded test baseline needs bm25, semantic and hybrid")
        return 1

    if args.record_test_baseline and args.fusion != BASELINE_FUSION:
        print("the recorded M2 test baseline needs --fusion equal_rrf")
        return 1
    if args.fusion != BASELINE_FUSION and (not args.out or not args.traces_out):
        print("A weighted run needs separate --out and --traces-out files to keep the M2 baseline intact.")
        return 1
    trace_path = Path(args.traces_out) if args.traces_out else WORK / f"traces_{args.split}.jsonl"
    conflict = trace_conflict(trace_path, args.fusion, runs_hybrid="hybrid" in modes)
    if conflict:
        print(conflict + " Write this run to a separate --traces-out file.")
        return 1

    t0 = time.time()
    bm25 = BM25Index.from_json_gz(args.index)
    load_s = time.time() - t0

    notes = {}
    qvecs = None
    vector_results: dict[str, list[dict]] = {}
    if "semantic" in modes or "hybrid" in modes:
        stores = []
        try:
            if args.vector_source == "db":
                from db_vectors import LiveVectors, ReadOnlyStore, get_dsn, verify_db
                dsn = get_dsn(args.db_url_file)
                n = max(1, args.workers)
                stores = [ReadOnlyStore(dsn) for _ in range(n)]
                notes["chunk_embeddings"] = verify_db(stores[0], load_jsonl(DATA / "chunks.jsonl"),
                                                      Path(args.index), EMBED_MODEL)
                retrievers = [LiveVectors(st) for st in stores]
            else:
                chunks, notes["chunk_embeddings"] = load_chunk_vectors()
                if chunks is None:
                    raise RuntimeError(notes["chunk_embeddings"])
                retrievers = [InMemoryVectorSearch(chunks, dict(bm25.movies))]
            qvecs, notes["query_embeddings"] = query_vectors([c["query"] for c in cases], args.embed_queries)
            if qvecs is None:
                raise RuntimeError(notes["query_embeddings"])

            checkpoint = Path(args.checkpoint) if args.checkpoint else None
            found: dict[str, list[dict]] = {}

            def key(c: dict) -> str:
                return hashlib.sha256((EMBED_MODEL + ":" + c["case_id"] + ":" + c["query"]).encode()).hexdigest()

            if checkpoint and checkpoint.exists():
                for row in load_jsonl(checkpoint):
                    found[row["key"]] = row["vectors"]
            todo = [c for c in cases if key(c) not in found]
            tv = time.time()

            def run_worker(w: int):
                local = []
                for c in todo[w::len(retrievers)]:
                    bm25_ids = [str(r["id"]) for r in bm25.search(c["query"], DEPTH)]
                    v = retrievers[w]
                    combined = getattr(v, "search_combined", None)
                    res = (combined(qvecs[c["query"]], DEPTH, bm25_ids) if combined
                           else v.search(qvecs[c["query"]], DEPTH))
                    local.append((key(c), res))
                    if checkpoint:
                        with writer_lock:
                            with open(checkpoint, "a", encoding="utf-8") as f:
                                f.write(json.dumps({"key": key(c), "vectors": res}, ensure_ascii=False) + "\n")
                return local

            import threading
            writer_lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=len(retrievers)) as pool:
                for local in pool.map(run_worker, range(len(retrievers))):
                    found.update(dict(local))
            vector_results = {c["case_id"]: found[key(c)] for c in cases}
            notes["vector_search_seconds"] = round(time.time() - tv, 2)
        except Exception as e:  # noqa: BLE001
            vector_results = {}
            # Database driver errors can include connection details; only show our own messages.
            msg = str(e) if isinstance(e, RuntimeError) else type(e).__name__
            notes["vector_error"] = msg
        finally:
            for st in stores:
                st.close()

    if args.record_test_baseline and not vector_results:
        print("vector search did not complete; not recording a test baseline:", notes.get("vector_error"))
        return 1

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results = {"split": args.split, "cases_file": str(cases_path.relative_to(ROOT)),
               "cases_sha256": sha256(cases_path), "index": args.index, "index_load_seconds": round(load_s, 2),
               "index_sha256": sha256(Path(args.index)), "depth": DEPTH, "rrf_k": 60,
               "fusion": args.fusion, "semantic_weight": fusion_semantic_weight(args.fusion),
               "vector_source": args.vector_source, "embedding_model": EMBED_MODEL,
               "code_commit": git_commit(), "finished_at_utc": started, "modes": {}, "notes": notes}
    traces = []
    t_all = time.time()
    bm25_cache = {}
    for c in cases:
        bm25_cache[c["case_id"]] = bm25.search(c["query"], DEPTH)

    for mode in modes:
        if mode in ("semantic", "hybrid") and not vector_results:
            results["modes"][mode] = {"status": "not run", "reason": notes.get("vector_error", "not available")}
            continue
        rows = []
        t1 = time.time()
        for c in cases:
            cid = c["case_id"]
            bm = bm25_cache[cid]
            bm25_ids = [r["id"] for r in bm]
            vr = vector_results.get(cid, []) if mode != "bm25" else []
            vector_ids = [r["id"] for r in vr]
            if mode == "bm25":
                ranked_rows = bm
            elif mode == "semantic":
                ranked_rows = vr
            else:
                h = hybrid_search(c["query"], bm25, StaticVectors(vr), lambda _q, cid=cid: qvecs[next(
                    x["query"] for x in cases if x["case_id"] == cid)], limit=2 * DEPTH, candidates=DEPTH,
                                  fusion=args.fusion)
                if h["mode"] != "hybrid":
                    raise RuntimeError(f"hybrid search fell back to BM25 for {cid}")
                if h.get("fusion") != args.fusion:
                    raise RuntimeError(f"hybrid search used fusion {h.get('fusion')} for {cid}, expected {args.fusion}")
                ranked_rows = h["results"]
            ranked = [r["id"] for r in ranked_rows]
            top_score = round(score_of(ranked_rows[0]), 6) if ranked_rows else None
            if mode == "hybrid" and ranked_rows:
                # The app rounds displayed scores to 3 decimals; use the exact RRF score here.
                top_score = hybrid_top_score(ranked[0], bm25_ids, vector_ids, args.fusion)
            relevant = set(c["relevant_ids"])
            row = {"case_id": cid, "answerable": c["answerable"], **{k: c.get(k) for k in SLICES}}
            if c["answerable"]:
                row.update(score_case(ranked, relevant))
            rows.append(row)
            traces.append({"case_id": cid, "split": args.split, "mode": mode, "query": c["query"],
                           "relevant_ids": c["relevant_ids"], "ranked_ids": ranked[:DEPTH],
                           "bm25_ids": bm25_ids, "vector_ids": vector_ids,
                           "top_score": top_score,
                           "rank_of_first_relevant": rank_of_first(ranked[:DEPTH], relevant) if relevant else None,
                           **({"fusion": args.fusion, "semantic_weight": fusion_semantic_weight(args.fusion)}
                              if mode == "hybrid" else {})})
        results["modes"][mode] = {"status": "run", "seconds": round(time.time() - t1, 2),
                                  "overall": aggregate(rows), "slices": slices(rows),
                                  "unsupported_cases_run": sum(1 for r in rows if not r["answerable"])}

    if args.split == "dev":
        answerable = {c["case_id"] for c in cases if c["answerable"]}
        thresholds = {}
        for mode in modes:
            scores = [t["top_score"] if t["top_score"] is not None else 0.0
                      for t in traces if t["mode"] == mode and t["case_id"] in answerable]
            if scores:
                thresholds[mode] = round(float(statistics.median(scores)), 6)
    else:
        thresholds = {}
        dev_out = HERE / "results" / "baseline_dev.json"
        if dev_out.exists():
            dev = json.loads(dev_out.read_text())
            thresholds = {m: v for m, v in dev.get("unsupported", {}).get("thresholds_from_dev", {}).items()
                          if m in modes and results["modes"][m]["status"] == "run"}
    results["unsupported"] = unsupported_report(cases, traces, thresholds)
    results["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results["retrieval_scoring_seconds"] = round(time.time() - t_all, 2)

    if args.record_test_baseline:
        results["run_purpose"] = ("Official initial baseline on the frozen test split for BM25, semantic and hybrid. "
                                  "Not for tuning. The earlier BM25-only test run was a preliminary baseline.")
    elif args.split == "test":
        results["run_purpose"] = "frozen test run"
    else:
        results["run_purpose"] = "dev evaluation"

    # Hybrid may not have run if vector search failed.
    conflict = trace_conflict(trace_path, args.fusion,
                              runs_hybrid=any(t["mode"] == "hybrid" for t in traces))
    if conflict:
        print(conflict + " Write this run to a separate --traces-out file.")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    with open(trace_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in traces)

    if args.record_test_baseline:
        ledger_path.write_text(json.dumps({
            "record": "Official baseline run of the frozen test split, with BM25, semantic and hybrid retrieval.",
            "finished_at_utc": results["finished_at_utc"],
            "results_file": str(out.resolve().relative_to(ROOT)) if out.resolve().is_relative_to(ROOT) else str(out),
            "results_sha256": sha256(out),
            "test_sha256": results["cases_sha256"],
            "code_commit": results["code_commit"],
            "previous_test_run": "At commit ed6e883, the earlier run evaluated BM25 only on test; semantic and hybrid "
                                 "could not run because no embeddings existed.",
            "policy": "Do not tune on this test split. Run it again only for the chosen final version.",
        }, indent=1) + "\n")

    for mode, r in results["modes"].items():
        if r["status"] == "run":
            o = r["overall"]
            print(f"{args.split} {mode}: n={o['n']} recall@5={o['recall@5']} recall@20={o['recall@20']} "
                  f"recall@50={o['recall@50']} mrr@10={o['mrr@10']}")
            u = results["unsupported"]["modes"].get(mode)
            if u:
                print(f"  unsupported confident-looking: {u['unsupported']['confident_looking']}/{u['unsupported']['n']}")
        else:
            print(f"{args.split} {mode}: not run ({r['reason']})")
    print("wrote", out, "and", trace_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
