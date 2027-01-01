#!/usr/bin/env python3
"""M4 final test run. Frozen test split, run once.

Systems:
  bm25: saved official test BM25 ranking
  equal_rrf: saved official test hybrid ranking (equal-weight RRF, k=60)
  weighted_rrf: weighted RRF, semantic weight 0.1, k=60, fused from the saved
    BM25 and vector candidate lists of the official test traces, using the app fusion code.

Does not call models. Refuses to overwrite an existing result.
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "cli"))
sys.path.insert(0, str(HERE))

from lib.rrf import rrf_combine_search_results, weighted_rrf_combine_search_results  # noqa: E402

SLICES = ["clue", "error", "style", "popularity", "region", "language", "adversarial"]
FROZEN = "021bf89388be60b8b174f42e71decae8b390806a5d5b5638941dea18b2ca76f6"


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def rank_of(ranked, relevant):
    rel = set(relevant)
    return next((k for k, q in enumerate(ranked, 1) if q in rel), None)


def summarize(cases, rankings):
    ans = [c for c in cases if c["answerable"]]
    per = {c["case_id"]: rank_of(rankings[c["case_id"]], c["relevant_ids"]) for c in ans}
    n = len(ans)

    def hits(k):
        return sum(1 for p in per.values() if p and p <= k)

    mrr = sum(1 / p for p in per.values() if p and p <= 10) / n
    overall = {
        "n": n,
        "recall@5": round(hits(5) / n, 4), "hits@5": hits(5),
        "recall@20": round(hits(20) / n, 4), "hits@20": hits(20),
        "recall@50": round(hits(50) / n, 4), "hits@50": hits(50),
        "mrr@10": round(mrr, 4),
    }
    sliced = {}
    for key in SLICES:
        groups = collections.defaultdict(list)
        for c in ans:
            groups[str(c.get(key))].append(c)
        sliced[key] = {}
        for value, group in sorted(groups.items()):
            nn = len(group)
            h5 = sum(1 for c in group if per[c["case_id"]] and per[c["case_id"]] <= 5)
            sliced[key][value] = {"n": nn, "recall@5": round(h5 / nn, 4), "hits@5": h5}
    comp = [c for c in ans if c.get("clue") == "comparison to another film"]
    overall["comparison_hits@5"] = sum(1 for c in comp if per[c["case_id"]] and per[c["case_id"]] <= 5)
    overall["comparison_n"] = len(comp)
    return overall, sliced, per


def paired_bootstrap(per_a, per_b, metric, b=10000, seed=20270102):
    import numpy as np

    ids = list(per_a)

    def val(p):
        if metric == "r5":
            return 1.0 if p and p <= 5 else 0.0
        return 1 / p if p and p <= 10 else 0.0

    d = np.array([val(per_a[i]) - val(per_b[i]) for i in ids])
    rng = np.random.default_rng(seed)
    n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(b)])
    return {
        "diff": round(float(d.mean()), 4),
        "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
        "cases_improved": int((d > 0).sum()),
        "cases_worsened": int((d < 0).sum()),
    }


def rows(ids):
    return [{"id": str(i), "title": "", "document": ""} for i in ids]


def main():
    out_path = HERE / "results" / "m4_test_run.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    cases_path = ROOT / "eval" / "m2" / "test.jsonl"
    digest = hashlib.sha256(cases_path.read_bytes()).hexdigest()
    if digest != FROZEN:
        raise SystemExit(f"test split hash mismatch: {digest}")
    cases = load_jsonl(cases_path)
    traces = collections.defaultdict(dict)
    for t in load_jsonl(ROOT / "eval" / "m2" / "work" / "traces_test.jsonl"):
        if t["split"] != "test":
            raise SystemExit("non-test trace")
        traces[t["case_id"]][t["mode"]] = t

    rankings = {"bm25": {}, "equal_rrf": {}, "weighted_rrf": {}}
    equal_reproduced = 0
    for c in cases:
        cid = c["case_id"]
        bm = traces[cid]["bm25"]
        hy = traces[cid]["hybrid"]
        rankings["bm25"][cid] = [str(x) for x in bm["ranked_ids"]]
        rankings["equal_rrf"][cid] = [str(x) for x in hy["ranked_ids"]]
        b = rows(hy["bm25_ids"])
        s = rows(hy["vector_ids"])
        equal = [str(r["id"]) for r in rrf_combine_search_results(b, s, 60)]
        equal_reproduced += equal[: len(rankings["equal_rrf"][cid])] == rankings["equal_rrf"][cid][: len(equal)]
        weighted = weighted_rrf_combine_search_results(b, s, 60, semantic_weight=0.1)
        rankings["weighted_rrf"][cid] = [str(r["id"]) for r in weighted]

    result = {
        "run": "M4 test run",
        "split": "test",
        "cases_sha256": digest,
        "chosen_config": "weighted_rrf, semantic weight 0.1, k=60, unrounded fusion scores",
        "equal_rrf_reproduced_from_candidates": equal_reproduced,
        "cases": len(cases),
        "systems": {},
        "paired": {},
    }
    pers = {}
    for name, ranking in rankings.items():
        overall, sliced, pers[name] = summarize(cases, ranking)
        result["systems"][name] = {"overall": overall, "slices": sliced}
    result["paired"]["weighted_rrf_minus_bm25"] = {
        "recall@5": paired_bootstrap(pers["weighted_rrf"], pers["bm25"], "r5"),
        "mrr@10": paired_bootstrap(pers["weighted_rrf"], pers["bm25"], "mrr"),
    }
    result["paired"]["weighted_rrf_minus_equal_rrf"] = {
        "recall@5": paired_bootstrap(pers["weighted_rrf"], pers["equal_rrf"], "r5"),
        "mrr@10": paired_bootstrap(pers["weighted_rrf"], pers["equal_rrf"], "mrr"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print("equal reproduced", equal_reproduced, "of", len(cases))
    for name, block in result["systems"].items():
        print(name, block["overall"])
        clue = block["slices"]["clue"]
        for value, row in clue.items():
            print("   clue", value, row)
    print(json.dumps(result["paired"], indent=1))


if __name__ == "__main__":
    main()
