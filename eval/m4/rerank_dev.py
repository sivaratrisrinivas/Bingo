#!/usr/bin/env python3
"""Hosted reranker experiment on dev. Cloudflare Workers AI @cf/baai/bge-reranker-base.

Reranks the top N films from weighted RRF. Two gates:
  cue: only queries with a comparison cue
  all: every dev query
Dev split only.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common4 import DATA, fuse, has_comparison_cue, load_dev, load_films, bm25_rows, Semantic  # noqa: E402
from index import BM25Index  # noqa: E402

MODEL = "@cf/baai/bge-reranker-base"


def rerank(query, docs):
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    token = os.environ["CLOUDFLARE_API_TOKEN"]
    body = {"query": query, "contexts": [{"text": d} for d in docs]}
    req = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode())
    ms = (time.perf_counter() - t0) * 1000
    if not data.get("success", True):
        raise RuntimeError("reranker error")
    return data["result"]["response"], ms, data["result"].get("meta", {})


def doc_text(film):
    parts = [film.get("title") or ""]
    if film.get("year"):
        parts.append(str(film["year"]))
    if film.get("languages"):
        parts.append(", ".join(film["languages"]))
    if film.get("cast"):
        parts.append("Starring " + ", ".join(film["cast"][:6]))
    plot = film.get("plot") or film.get("intro") or ""
    parts.append(plot[:1200])
    return ". ".join(p for p in parts if p)


def main():
    cases, tr = load_dev()
    films = load_films()
    bm25 = BM25Index.from_json_gz(DATA / "bm25_index.json.gz")
    sem = Semantic("/workspace/bingo-m3-work/chunk_vectors.npz")
    qe = json.loads((HERE.parent / "m2" / "work" / "query_embeddings.json").read_text())["vectors"]
    cache_path = HERE / "work" / "rerank_dev.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    depth = 20
    for c in cases:
        cid = c["case_id"]
        if cid in cache:
            continue
        b = bm25_rows(bm25, c["query"])
        s = sem.rank(qe[c["query"]])
        ranked = fuse(b, s, "weighted_rrf", 0.1)
        head = ranked[:depth]
        docs = [doc_text(films[q]) for q in head]
        try:
            resp, ms, meta = rerank(c["query"], docs)
        except Exception as e:  # noqa: BLE001
            print(cid, "failed", type(e).__name__)
            time.sleep(2)
            continue
        order = sorted(resp, key=lambda x: -x["score"])
        new_head = [head[item["id"]] for item in order]
        cache[cid] = {
            "cue": has_comparison_cue(c["query"]),
            "latency_ms": round(ms, 1),
            "neurons": meta.get("neurons"),
            "input_tokens": meta.get("cost_metric_value_1"),
            "reranked_head": new_head,
            "original_head": head,
            "tail": ranked[depth:],
        }
        cache_path.write_text(json.dumps(cache) + "\n")
        print(cid, round(ms), meta.get("neurons"), "cue" if cache[cid]["cue"] else "")
    print("done", len(cache))


if __name__ == "__main__":
    main()
