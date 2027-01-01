#!/usr/bin/env python3
"""M3 error analysis and dev-only fusion experiments.

Reads only the dev split (eval/m2/dev.jsonl and eval/m2/work/traces_dev.jsonl). The test
split is never opened here.

Semantic and hybrid rankings come from the saved M2 traces, which called the app's
bingo.search_with_details function. Chunk-level diagnosis reads chunk vectors from the live
database in a read-only transaction (or from a cached npz written by that read).

Usage:
  python eval/m3/error_analysis.py --chunk-vectors /path/chunk_vectors.npz [--synopsis-vectors /path/synopsis_vectors.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "cli"))
from lib.rrf import rrf_combine_search_results  # noqa: E402

M2 = ROOT / "eval" / "m2"


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load_dev():
    cases = load_jsonl(M2 / "dev.jsonl")
    tr = collections.defaultdict(dict)
    for t in load_jsonl(M2 / "work" / "traces_dev.jsonl"):
        assert t["split"] == "dev"
        tr[t["case_id"]][t["mode"]] = t
    return cases, tr


def metrics(cases, rank_fn):
    ans = [c for c in cases if c["answerable"]]
    r5 = r20 = r50 = 0
    mrr = 0.0
    per = {}
    for c in ans:
        rl = rank_fn(c)
        rel = set(c["relevant_ids"])
        pos = next((k for k, q in enumerate(rl, 1) if q in rel), None)
        r5 += bool(pos and pos <= 5)
        r20 += bool(pos and pos <= 20)
        r50 += bool(pos and pos <= 50)
        mrr += 1 / pos if pos and pos <= 10 else 0.0
        per[c["case_id"]] = pos
    n = len(ans)
    return {"n": n, "recall@5": round(r5 / n, 4), "hits@5": r5, "recall@20": round(r20 / n, 4), "hits@20": r20,
            "recall@50": round(r50 / n, 4), "hits@50": r50, "mrr@10": round(mrr / n, 4)}, per


def weighted_rrf(bm25_ids, sem_ids, ws=1.0, k=60):
    """RRF with weight 1 on BM25 and ws on semantic, no score rounding, ties keep insertion order."""
    sc, ins = {}, []
    for r, q in enumerate(bm25_ids, 1):
        if q not in sc:
            sc[q] = 0.0
            ins.append(q)
        sc[q] += 1 / (k + r)
    for r, q in enumerate(sem_ids, 1):
        if q not in sc:
            sc[q] = 0.0
            ins.append(q)
        sc[q] += ws / (k + r)
    pos = {q: i for i, q in enumerate(ins)}
    return sorted(sc, key=lambda q: (-sc[q], pos[q]))


def app_rrf(bm25_ids, sem_ids, k=60):
    return [r["id"] for r in rrf_combine_search_results(
        [{"id": q, "title": ""} for q in bm25_ids], [{"id": q, "title": ""} for q in sem_ids], k)]


def paired_bootstrap(per_a, per_b, metric, b=10000, seed=20270102):
    ids = list(per_a)

    def val(p):
        if metric == "r5":
            return 1.0 if p and p <= 5 else 0.0
        return 1 / p if p and p <= 10 else 0.0
    d = np.array([val(per_a[i]) - val(per_b[i]) for i in ids])
    rng = np.random.default_rng(seed)
    n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(b)])
    return {"diff": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
            round(float(np.percentile(bs, 97.5)), 4)],
            "cases_improved": int((d > 0).sum()), "cases_worsened": int((d < 0).sum())}


def chunk_diagnosis(cases, tr, npz_path, qe):
    z = np.load(npz_path)
    qids, idx, V = z["qids"], z["idx"], z["V"].astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    films = sorted(set(qids.tolist()))
    fi = {q: i for i, q in enumerate(films)}
    per_case = []
    repro = 0
    for c in cases:
        qv = np.array(qe[c["query"]], dtype=np.float32)
        qv /= np.linalg.norm(qv)
        s = V @ qv
        c1 = np.full(len(films), np.nan)
        c2 = np.full(len(films), np.nan)
        for j, (q, k) in enumerate(zip(qids, idx)):
            (c1 if k == 1 else c2)[fi[q]] = s[j]
        mx = np.where(np.isnan(c2), c1, np.maximum(c1, np.nan_to_num(c2, -2)))
        variants = {
            "max_chunk (current)": mx,
            "chunk1_intro_only": c1,
            "chunk2_plot_else_chunk1": np.where(np.isnan(c2), c1, c2),
            "mean_of_chunks": np.where(np.isnan(c2), c1, (c1 + c2) / 2),
        }
        ranks = {k: [films[i] for i in np.argsort(-v, kind="stable")] for k, v in variants.items()}
        repro += ranks["max_chunk (current)"][:50] == tr[c["case_id"]]["semantic"]["ranked_ids"][:50]
        per_case.append((c, c1, c2, ranks))
    win_top10 = collections.Counter()
    win_target = collections.Counter()
    for c, c1, c2, ranks in per_case:
        for q in ranks["max_chunk (current)"][:10]:
            i = fi[q]
            win_top10["only_chunk1" if np.isnan(c2[i]) else "chunk1_intro" if c1[i] >= c2[i] else "chunk2_plot"] += 1
        if c["answerable"]:
            i = fi[c["relevant_ids"][0]]
            win_target["only_chunk1" if np.isnan(c2[i]) else "chunk1_intro" if c1[i] >= c2[i] else "chunk2_plot"] += 1
    out = {"local_semantic_reproduces_trace_top50": f"{repro}/{len(cases)}",
           "winning_chunk_among_semantic_top10_all_dev_cases": dict(win_top10),
           "winning_chunk_for_target_answerable_dev": dict(win_target), "variants": {}}
    rank_maps = {}
    for name in per_case[0][3]:
        m = {c["case_id"]: r[name] for c, _, _, r in per_case}
        rank_maps[name] = m
        out["variants"][name] = metrics(cases, lambda c, m=m: m[c["case_id"]])[0]
    return out, rank_maps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-vectors", required=True)
    ap.add_argument("--synopsis-vectors")
    ap.add_argument("--out", default=str(HERE / "results" / "m3_dev_experiments.json"))
    a = ap.parse_args()
    cases, tr = load_dev()
    qe = json.loads((M2 / "work" / "query_embeddings.json").read_text())["vectors"]
    res = {"split": "dev", "note": "Dev only. Test split not read."}
    base = {}
    pers = {}
    for m in ("bm25", "semantic", "hybrid"):
        base[m], pers[m] = metrics(cases, lambda c, m=m: tr[c["case_id"]][m]["ranked_ids"])
    res["baseline_dev"] = base
    same = sum(app_rrf(tr[c["case_id"]]["hybrid"]["bm25_ids"], tr[c["case_id"]]["hybrid"]["vector_ids"])[:50]
               == tr[c["case_id"]]["hybrid"]["ranked_ids"] for c in cases)
    res["app_rrf_recomputed_equals_trace"] = f"{same}/{len(cases)}"

    def hy(c):
        return tr[c["case_id"]]["hybrid"]["bm25_ids"], tr[c["case_id"]]["hybrid"]["vector_ids"]

    exps = {}
    exps["unrounded_equal_rrf"] = metrics(cases, lambda c: weighted_rrf(*hy(c)))[0]
    exps["rrf_semantic_weight"] = {str(ws): metrics(cases, lambda c, ws=ws: weighted_rrf(*hy(c), ws=ws))[0]
                                  for ws in (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0)}
    exps["rrf_k_equal_weights"] = {str(k): metrics(cases, lambda c, k=k: weighted_rrf(*hy(c), k=k))[0]
                                  for k in (0, 1, 5, 10, 20, 30, 60, 100)}
    exps["rrf_k_semantic_weight_0.2"] = {str(k): metrics(cases, lambda c, k=k: weighted_rrf(*hy(c), ws=0.2, k=k))[0]
                                        for k in (0, 1, 5, 10, 20, 30, 60, 100)}
    exps["candidate_depth_equal_weights"] = {
        str(d): metrics(cases, lambda c, d=d: weighted_rrf(hy(c)[0][:d], hy(c)[1][:d]))[0] for d in (5, 10, 20, 30, 50)}
    ties = 0
    changed = 0
    for c in cases:
        b, s = hy(c)
        rr = rrf_combine_search_results([{"id": q, "title": ""} for q in b], [{"id": q, "title": ""} for q in s], 60)
        top = [r["score"] for r in rr[:10]]
        ties += len(top) - len(set(top))
        changed += set(app_rrf(b, s)[:5]) != set(weighted_rrf(b, s)[:5])
    res["score_rounding"] = {
        "note": "cli/lib/rrf.py rounds RRF scores to 3 decimals through format_search_result, which creates ties.",
        "top10_slots_tied_on_rounded_score_sum_over_130_dev_cases": ties,
        "dev_cases_whose_top5_set_changes_without_rounding": changed}
    diag, rank_maps = chunk_diagnosis(cases, tr, a.chunk_vectors, qe)
    res["chunk_diagnosis"] = diag
    c1map = rank_maps["chunk1_intro_only"]
    exps["chunk1_semantic_weighted_rrf"] = {
        str(ws): metrics(cases, lambda c, ws=ws: weighted_rrf(hy(c)[0], c1map[c["case_id"]][:50], ws=ws))[0]
        for ws in (0.1, 0.2, 0.3, 0.5, 1.0)}
    if a.synopsis_vectors:
        syn = json.loads(Path(a.synopsis_vectors).read_text())
        films = sorted(syn)
        S = np.array([syn[q] for q in films], dtype=np.float32)
        S /= np.linalg.norm(S, axis=1, keepdims=True)
        sr = {}
        for c in cases:
            qv = np.array(qe[c["query"]], dtype=np.float32)
            qv /= np.linalg.norm(qv)
            sr[c["case_id"]] = [films[i] for i in np.argsort(-(S @ qv))[:50]]
        exps["synopsis_semantic"] = metrics(cases, lambda c: sr[c["case_id"]])[0]
        exps["synopsis_weighted_rrf"] = {
            str(ws): metrics(cases, lambda c, ws=ws: weighted_rrf(hy(c)[0], sr[c["case_id"]], ws=ws))[0]
            for ws in (0.1, 0.2, 0.3, 0.5, 1.0)}
    exps["convex_score_fusion"] = convex_experiments(cases, tr, a.chunk_vectors, qe)
    res["experiments"] = exps
    _, p_w = metrics(cases, lambda c: weighted_rrf(*hy(c), ws=0.1))
    res["paired_bootstrap_dev"] = {
        "wrrf_ws0.1_minus_bm25_recall@5": paired_bootstrap(p_w, pers["bm25"], "r5"),
        "wrrf_ws0.1_minus_bm25_mrr@10": paired_bootstrap(p_w, pers["bm25"], "mrr"),
        "wrrf_ws0.1_minus_hybrid_recall@5": paired_bootstrap(p_w, pers["hybrid"], "r5"),
        "wrrf_ws0.1_minus_hybrid_mrr@10": paired_bootstrap(p_w, pers["hybrid"], "mrr"),
        "hybrid_minus_bm25_recall@5": paired_bootstrap(pers["hybrid"], pers["bm25"], "r5"),
        "hybrid_minus_bm25_mrr@10": paired_bootstrap(pers["hybrid"], pers["bm25"], "mrr"),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))




def convex_experiments(cases, tr, npz_path, qe):
    """Score fusion: alpha * normalized BM25 + (1 - alpha) * normalized semantic, over the union of top 50."""
    sys.path.insert(0, str(ROOT / "api"))
    from index import BM25Index
    import os
    data = Path(os.environ.get("BINGO_DATA", "/workspace/bingo-data/full"))
    bm = BM25Index.from_json_gz(data / "bm25_index.json.gz")
    z = np.load(npz_path)
    qids, idx, V = z["qids"], z["idx"], z["V"].astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    films = sorted(set(qids.tolist()))
    fi = {q: i for i, q in enumerate(films)}

    def sem(query, variant):
        qv = np.array(qe[query], dtype=np.float32)
        qv /= np.linalg.norm(qv)
        s = V @ qv
        c1 = np.full(len(films), np.nan)
        c2 = np.full(len(films), np.nan)
        for j, (q, k) in enumerate(zip(qids, idx)):
            (c1 if k == 1 else c2)[fi[q]] = s[j]
        sc = np.where(np.isnan(c2), c1, np.maximum(c1, np.nan_to_num(c2, -2))) if variant == "max" else c1
        return dict(zip(films, sc.tolist()))

    def normalize(vals, how):
        arr = np.array(vals, dtype=float)
        if how == "minmax":
            lo, hi = arr.min(), arr.max()
            return (arr - lo) / (hi - lo) if hi > lo else np.ones_like(arr)
        if how == "max":
            return arr / arr.max() if arr.max() > 0 else arr
        sd = arr.std() or 1.0
        return (arr - arr.mean()) / sd

    cache = {}

    def cands(c, variant):
        key = (c["case_id"], variant)
        if key not in cache:
            b = bm.search(c["query"], 50)
            cache[key] = ({str(r["id"]): r["score"] for r in b}, [str(r["id"]) for r in b], sem(c["query"], variant))
        return cache[key]

    def rank(c, alpha, how, variant):
        bs, border, ss = cands(c, variant)
        sorder = sorted(ss, key=lambda q: -ss[q])[:50]
        ids = list(dict.fromkeys(border + sorder))
        nb = normalize([bs.get(q, 0.0) for q in ids], how)
        ns = normalize([ss[q] for q in ids], how)
        sc = dict(zip(ids, alpha * nb + (1 - alpha) * ns))
        bpos = {q: i for i, q in enumerate(border)}
        return sorted(ids, key=lambda q: (-sc[q], bpos.get(q, 999)))

    out = {}
    for how, variant, alphas in (("minmax", "max", (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)),
                                 ("max", "max", (0.7, 0.8, 0.9, 0.95)),
                                 ("z", "max", (0.7, 0.8, 0.9, 0.95)),
                                 ("minmax", "chunk1", (0.7, 0.8, 0.85, 0.9))):
        out[f"{how}_{variant}"] = {str(a): metrics(cases, lambda c, a=a: rank(c, a, how, variant))[0] for a in alphas}
    return out


if __name__ == "__main__":
    main()
