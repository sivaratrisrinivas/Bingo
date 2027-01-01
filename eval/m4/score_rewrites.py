#!/usr/bin/env python3
"""Score Groq query rewrites on dev, against weighted RRF. Dev split only."""
from __future__ import annotations

import json
import os
import statistics
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common4 import (  # noqa: E402
    DATA, Semantic, bm25_rows, fuse, load_dev, load_films, metrics, paired_bootstrap,
    reference_films, title_index,
)
from index import BM25Index  # noqa: E402


def embed(texts):
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    token = os.environ["CLOUDFLARE_API_TOKEN"]
    req = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/baai/bge-m3",
        data=json.dumps({"text": texts}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    return data["result"]["data"]


def demote(ranked, refs):
    if not refs:
        return ranked
    refs = set(refs)
    return [q for q in ranked if q not in refs]


def main():
    cases, _ = load_dev()
    films = load_films()
    ti = title_index(films)
    bm25 = BM25Index.from_json_gz(DATA / "bm25_index.json.gz")
    sem = Semantic("/workspace/bingo-m3-work/chunk_vectors.npz")
    qe = json.loads((HERE.parent / "m2" / "work" / "query_embeddings.json").read_text())["vectors"]
    rewrites = json.loads((HERE / "work" / "rewrites_dev.json").read_text())
    assert all(v.get("provider") == "groq" for v in rewrites.values())

    cache_path = HERE / "work" / "rewrite_embeddings.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    missing = []
    for v in rewrites.values():
        rw = (v.get("rewritten") or "").strip()
        if rw and rw != v["query"].strip() and rw not in cache:
            missing.append(rw)
    missing = list(dict.fromkeys(missing))
    if missing:
        for q, vec in zip(missing, embed(missing)):
            cache[q] = vec
        cache_path.write_text(json.dumps(cache))

    weighted, rewritten, rewritten_demote = {}, {}, {}
    for c in cases:
        cid = c["case_id"]
        weighted[cid] = fuse(bm25_rows(bm25, c["query"]), sem.rank(qe[c["query"]]), "weighted_rrf", 0.1)
        rec = rewrites.get(cid)
        rw = (rec.get("rewritten") or "").strip() if rec else ""
        if rw and rw != c["query"].strip():
            ranked = fuse(bm25_rows(bm25, rw), sem.rank(cache[rw]), "weighted_rrf", 0.1)
        else:
            ranked = weighted[cid]
        rewritten[cid] = ranked
        refs = reference_films(c["query"], ti)
        rewritten_demote[cid] = demote(ranked, refs)

    systems = {
        "weighted_rrf": weighted,
        "groq_rewrite": rewritten,
        "groq_rewrite_plus_demote_named": rewritten_demote,
    }
    out = {"split": "dev", "systems": {}, "paired_vs_weighted_rrf": {}, "comparison_cases": []}
    pers = {}
    for name, r in systems.items():
        out["systems"][name], pers[name] = metrics(cases, r)
    for name in systems:
        if name == "weighted_rrf":
            continue
        out["paired_vs_weighted_rrf"][name] = {
            "recall@5": paired_bootstrap(pers[name], pers["weighted_rrf"], "r5"),
            "mrr@10": paired_bootstrap(pers[name], pers["weighted_rrf"], "mrr"),
        }
    for c in cases:
        if c["answerable"] and c["clue"] == "comparison to another film":
            out["comparison_cases"].append({
                "case_id": c["case_id"],
                "target": c["target_title"],
                **{k: pers[k][c["case_id"]] for k in systems},
            })
    lats = [v["latency_ms"] for v in rewrites.values() if v.get("latency_ms") is not None]
    toks_in = [v["usage"]["prompt_tokens"] for v in rewrites.values()]
    toks_out = [v["usage"]["completion_tokens"] for v in rewrites.values()]
    out["rewrite_calls"] = {
        "n": len(rewrites),
        "provider": "groq",
        "model": "openai/gpt-oss-20b",
        "latency_ms_p50": statistics.median(lats),
        "latency_ms_mean": round(statistics.mean(lats), 1),
        "latency_ms_min": min(lats),
        "latency_ms_max": max(lats),
        "prompt_tokens_mean": round(statistics.mean(toks_in), 1),
        "completion_tokens_mean": round(statistics.mean(toks_out), 1),
        "changed": sum(1 for v in rewrites.values() if (v.get("rewritten") or "").strip() != v["query"].strip()),
    }
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "dev_rewrite.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    for k, v in out["systems"].items():
        print(k, v)
    for k, v in out["paired_vs_weighted_rrf"].items():
        print(k, v)
    print("latency", out["rewrite_calls"])
    for row in out["comparison_cases"]:
        print(row)


if __name__ == "__main__":
    main()
