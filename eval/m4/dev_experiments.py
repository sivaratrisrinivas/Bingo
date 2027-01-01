#!/usr/bin/env python3
"""M4 dev experiments: fusion modes and comparison-slice fixes. Dev split only.

Reads dev cases, saved dev traces, the cached dev query embeddings, and the chunk vectors
cached by M3 from a read-only database read. Never opens the test split.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common4 import (  # noqa: E402
    BM25Index, DATA, Semantic, bm25_rows, fuse, load_dev, load_films, metrics,
    paired_bootstrap, reference_films, title_index,
)


def demote(ranked, refs, how="drop"):
    if not refs:
        return ranked
    refs = set(refs)
    if how == "drop":
        return [q for q in ranked if q not in refs]
    keep = [q for q in ranked if q not in refs]
    return keep + [q for q in ranked if q in refs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-vectors", default="/workspace/bingo-m3-work/chunk_vectors.npz")
    ap.add_argument("--out", default=str(HERE / "results" / "dev_fusion_and_demotion.json"))
    a = ap.parse_args()
    cases, tr = load_dev()
    films = load_films()
    tindex = title_index(films)
    bm25 = BM25Index.from_json_gz(DATA / "bm25_index.json.gz")
    sem = Semantic(a.chunk_vectors)
    qe = json.loads((HERE.parent / "m2" / "work" / "query_embeddings.json").read_text())["vectors"]

    lists = {}
    repro = {"bm25": 0, "semantic": 0}
    for c in cases:
        b = bm25_rows(bm25, c["query"])
        s = sem.rank(qe[c["query"]])
        lists[c["case_id"]] = (b, s)
        repro["bm25"] += [r["id"] for r in b] == [str(x) for x in tr[c["case_id"]]["bm25"]["ranked_ids"]]
        repro["semantic"] += [r["id"] for r in s][:50] == [str(x) for x in tr[c["case_id"]]["semantic"]["ranked_ids"]][:50]

    rankings = {}
    rankings["bm25"] = {c["case_id"]: [str(x) for x in tr[c["case_id"]]["bm25"]["ranked_ids"]] for c in cases}
    rankings["semantic"] = {c["case_id"]: [str(x) for x in tr[c["case_id"]]["semantic"]["ranked_ids"]] for c in cases}
    rankings["equal_rrf_app"] = {c["case_id"]: [str(x) for x in tr[c["case_id"]]["hybrid"]["ranked_ids"]] for c in cases}
    rankings["weighted_rrf"] = {c["case_id"]: fuse(*lists[c["case_id"]], "weighted_rrf", 0.1) for c in cases}

    refs = {c["case_id"]: reference_films(c["query"], tindex) for c in cases}
    for how in ("drop", "end"):
        rankings[f"weighted_rrf_demote_named_{how}"] = {
            c["case_id"]: demote(rankings["weighted_rrf"][c["case_id"]], refs[c["case_id"]], how) for c in cases}
        rankings[f"equal_rrf_demote_named_{how}"] = {
            c["case_id"]: demote(rankings["equal_rrf_app"][c["case_id"]], refs[c["case_id"]], how) for c in cases}

    out = {"split": "dev", "recomputed_lists_equal_saved_traces": repro, "systems": {}, "paired_vs_weighted_rrf": {},
           "reference_films_detected": {c["case_id"]: sorted(refs[c["case_id"]]) for c in cases if refs[c["case_id"]]}}
    pers = {}
    for name, r in rankings.items():
        out["systems"][name], pers[name] = metrics(cases, r)
    for name in rankings:
        if name == "weighted_rrf":
            continue
        out["paired_vs_weighted_rrf"][name] = {
            "recall@5": paired_bootstrap(pers[name], pers["weighted_rrf"], "r5"),
            "mrr@10": paired_bootstrap(pers[name], pers["weighted_rrf"], "mrr"),
        }
    # per comparison case positions
    comp = []
    for c in cases:
        if c["answerable"] and c["clue"] == "comparison to another film":
            comp.append({"case_id": c["case_id"], "target": c["target_title"],
                         "refs": [films[q]["title"] for q in refs[c["case_id"]]],
                         **{k: pers[k][c["case_id"]] for k in rankings}})
    out["comparison_cases"] = comp
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("repro", repro)
    for k, v in out["systems"].items():
        print(f"{k:36s} R@5 {v['recall@5']} ({v['hits@5']}) R@20 {v['recall@20']} ({v['hits@20']}) R@50 {v['recall@50']} ({v['hits@50']}) MRR {v['mrr@10']} comp {v['comparison_hits@5']}/{v['comparison_n']}")
    for k, v in out["paired_vs_weighted_rrf"].items():
        print(f"  {k} - weighted: R@5 {v['recall@5']} MRR {v['mrr@10']}")
    for c in comp:
        print("  ", c)


if __name__ == "__main__":
    main()
