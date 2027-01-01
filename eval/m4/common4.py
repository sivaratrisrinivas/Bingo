"""Shared helpers for M4 dev experiments. Dev split only."""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
M2 = ROOT / "eval" / "m2"
DATA = Path(os.environ.get("BINGO_DATA", "/workspace/bingo-data/full"))
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "cli"))

from index import BM25Index  # noqa: E402
from lib.rrf import rrf_combine_search_results, weighted_rrf_combine_search_results  # noqa: E402


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def load_dev():
    cases = load_jsonl(M2 / "dev.jsonl")
    tr = collections.defaultdict(dict)
    for t in load_jsonl(M2 / "work" / "traces_dev.jsonl"):
        assert t["split"] == "dev"
        tr[t["case_id"]][t["mode"]] = t
    return cases, tr


def load_films():
    return {f["qid"]: f for f in load_jsonl(DATA / "films.jsonl")}


class Semantic:
    """Exact semantic ranking from the live chunk vectors cached by M3 (read-only copy)."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        self.qids, idx, V = z["qids"], z["idx"], z["V"].astype(np.float32)
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        self.V = V
        self.films = sorted(set(self.qids.tolist()))
        fi = {q: i for i, q in enumerate(self.films)}
        self.fi = fi
        self.rows = [(fi[q], int(k)) for q, k in zip(self.qids, idx)]

    def rank(self, qvec, depth=50):
        qv = np.array(qvec, dtype=np.float32)
        qv /= np.linalg.norm(qv)
        s = self.V @ qv
        best = np.full(len(self.films), -2.0)
        for j, (i, _) in enumerate(self.rows):
            if s[j] > best[i]:
                best[i] = s[j]
        order = np.argsort(-best, kind="stable")[:depth]
        return [{"id": self.films[i], "title": "", "score": float(best[i])} for i in order]


def bm25_rows(bm25, query, depth=50):
    return [{"id": str(r["id"]), "title": r.get("title", ""), "score": r["score"]} for r in bm25.search(query, depth)]


def fuse(bm25_results, sem_results, fusion="weighted_rrf", ws=0.1, k=60):
    if fusion == "equal_rrf":
        return [str(r["id"]) for r in rrf_combine_search_results(bm25_results, sem_results, k)]
    return [str(r["id"]) for r in weighted_rrf_combine_search_results(bm25_results, sem_results, k, semantic_weight=ws)]


def norm_title(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


CUE = re.compile(
    r"\b(like|kinda like|kind of like|similar to|jaisa|jaisi|jaise|jaesa|looks like|sounds like)\b|\bvibes\b",
    re.I,
)


GENERIC = {"film", "movie", "hero", "mother", "brothers", "brother", "company", "the town", "indian",
           "life", "love story", "ghost", "detective", "village", "the village", "room", "the family",
           "star trek", "mission impossible"}


def title_index(films, use_base=True):
    """English catalog titles (and Latin-script alternate titles) mapped to film ids.

    Generic alternate titles such as "Film" are dropped, and so are titles that are common words.
    """
    idx = collections.defaultdict(set)
    for q, f in films.items():
        names = [f["title"]] + [a for a in (f.get("alt_titles") or []) if a and a.isascii()]
        for n in names:
            t = norm_title(n or "")
            if len(t) >= 4 and not t.isdigit() and t not in GENERIC:
                idx[t].add(q)
        # title without a trailing subtitle after colon
        base = norm_title(re.split(r":", f["title"])[0])
        if len(base) >= 6 and not base.isdigit():
            idx[base].add(q)
    return idx


def mentioned_films(query, tindex, films):
    """Catalog films whose title appears in the query as whole words."""
    qn = " " + norm_title(query) + " "
    hits = {}
    for t, qs in tindex.items():
        if " " + t + " " in qn:
            for q in qs:
                hits.setdefault(q, t)
    # drop titles contained in a longer matched title
    out = {}
    for q, t in hits.items():
        if not any(t != u and (" " + t + " ") in (" " + u + " ") for u in hits.values()):
            out[q] = t
    return out


def has_comparison_cue(query):
    return bool(CUE.search(query))


def rank_of(ranked, relevant):
    rel = set(relevant)
    return next((k for k, q in enumerate(ranked, 1) if q in rel), None)


def metrics(cases, rankings):
    ans = [c for c in cases if c["answerable"]]
    per = {}
    for c in ans:
        per[c["case_id"]] = rank_of(rankings[c["case_id"]], c["relevant_ids"])
    n = len(ans)

    def hits(k):
        return sum(1 for p in per.values() if p and p <= k)
    mrr = sum(1 / p for p in per.values() if p and p <= 10) / n
    comp = [c for c in ans if c["clue"] == "comparison to another film"]
    return {
        "n": n,
        "recall@5": round(hits(5) / n, 4), "hits@5": hits(5),
        "recall@20": round(hits(20) / n, 4), "hits@20": hits(20),
        "recall@50": round(hits(50) / n, 4), "hits@50": hits(50),
        "mrr@10": round(mrr, 4),
        "comparison_hits@5": sum(1 for c in comp if per[c["case_id"]] and per[c["case_id"]] <= 5),
        "comparison_n": len(comp),
    }, per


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
    return {"diff": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
            "cases_improved": int((d > 0).sum()), "cases_worsened": int((d < 0).sum())}


def _word_spans(text):
    """Normalized words with their spans in the original text."""
    out = []
    for m in re.finditer(r"\S+", text):
        w = norm_title(m.group(0))
        for part in w.split():
            out.append((part, m.start(), m.end(), m.group(0)))
    return out


def reference_films(query, tindex, window_words=4):
    """Films named as a comparison reference: a catalog title that follows a comparison cue
    within a few words. A one-word title must be capitalized in the query, so ordinary words
    such as "mother" or "hero" are not treated as film names.
    """
    if not has_comparison_cue(query):
        return {}
    words = _word_spans(query)
    cue_pos = []
    for i, (w, s, e, raw) in enumerate(words):
        if w in {"like", "jaisa", "jaisi", "jaise", "jaesa", "similar"}:
            if w == "like" and i > 0 and words[i - 1][0] in {"would", "i"} and i + 1 < len(words) and words[i + 1][0] == "to":
                continue
            cue_pos.append(i)
        if w == "vibes":
            cue_pos.append(i - 2)
    found = {}
    for ci in cue_pos:
        start = ci + 1
        for j in range(start, min(len(words), start + window_words + 6)):
            for n in range(1, 9):
                if j + n > len(words):
                    break
                phrase = " ".join(w for w, *_ in words[j:j + n])
                if phrase in tindex and (j - start) <= window_words:
                    if n == 1 and not words[j][3][:1].isupper():
                        continue
                    for q in tindex[phrase]:
                        if q not in found or len(phrase) > len(found[q]):
                            found[q] = phrase
    # keep the longest phrase when titles nest (Rambo vs Rambo: First Blood Part II)
    out = {}
    for q, t in found.items():
        if not any(t != u and (" " + t + " ") in (" " + u + " ") for u in found.values()):
            out[q] = t
    return out
