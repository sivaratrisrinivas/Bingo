"""Hybrid search for the Bingo web app: BM25 plus vector search, fused with RRF.

This package reuses the BM25 tokenizer and scoring from cli/lib/keyword_search.py and the
RRF code from cli/lib/rrf.py, so it ranks the same way as the old code. The one change is
that BM25 no longer pads short result lists with zero-score movies.

The BM25 index is built offline and stored as gzip-compressed JSON (see build_index.py).
Vector search runs in Postgres with pgvector in phase B. Until then, VectorSearch can be
an in-memory list of chunk vectors, which is what the tests use.
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import os
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)
from typing import Protocol

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Reuse the existing tokenizer and RRF code from the CLI package.
if str(ROOT / "cli") not in sys.path:
    sys.path.insert(0, str(ROOT / "cli"))

from lib import search_utils

# The CLI reads stopwords from data/, which is not committed. Ship a copy next to this file.
if not os.path.exists(search_utils.STOPWORDS_PATH) and (HERE / "stopwords.txt").exists():
    search_utils.STOPWORDS_PATH = str(HERE / "stopwords.txt")
    search_utils._stopwords_cached.cache_clear()

from lib.keyword_search import InvertedIndex
from lib.rrf import (
    FUSION_EQUAL,
    fusion_mode,
    rrf_combine_search_results,
    semantic_weight,
    weighted_rrf_combine_search_results,
)
from lib.search_utils import RRF_K

CANDIDATES = 50
DEFAULT_LIMIT = 5
INDEX_FORMAT_VERSION = 1


def document_text(doc: dict) -> str:
    """Text that BM25 indexes for one film: titles, year, director, cast, intro and plot."""
    parts = [doc.get("title", "")]
    parts.extend(doc.get("alt_titles") or [])
    if doc.get("year"):
        parts.append(str(doc["year"]))
    parts.extend(doc.get("directors") or [])
    parts.extend(doc.get("cast") or [])
    parts.append(doc.get("intro") or doc.get("description") or "")
    parts.append(doc.get("plot") or "")
    return " ".join(p for p in parts if p)


class BM25Index:
    """BM25 over a fixed list of films, using the existing InvertedIndex scoring."""

    def __init__(self) -> None:
        self.idx = InvertedIndex()
        self.movies: dict = {}

    @classmethod
    def build(cls, docs: list[dict]) -> BM25Index:
        self = cls()
        for doc in docs:
            doc_id = doc["id"]
            # The old bm25_search reads doc["description"] for display. Point it at the intro.
            self.idx.docmap[doc_id] = {**doc, "description": doc.get("description") or doc.get("intro") or ""}
            self.idx._InvertedIndex__add_document(doc_id, document_text(doc))
            meta = {k: v for k, v in doc.items() if k not in ("intro", "plot", "description")}
            intro = doc.get("intro") or doc.get("description") or ""
            meta["intro_preview"] = intro[:600]
            self.movies[doc_id] = meta
        return self

    def search(self, query: str, limit: int = CANDIDATES) -> list[dict]:
        """Top matches with a positive BM25 score. Zero-score padding is dropped."""
        if limit <= 0:
            if not isinstance(query, str):
                raise TypeError("query must be a string")
            return []
        return self.idx.positive_bm25_results(query, limit)

    def to_json_gz(self, path: str | Path) -> None:
        payload = {
            "format": INDEX_FORMAT_VERSION,
            "doc_ids": list(self.idx.docmap.keys()),
            "doc_lengths": self.idx.doc_lengths,
            "term_frequencies": {d: dict(tf) for d, tf in self.idx.term_frequencies.items()},
            "movies": self.movies,
        }
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json_gz(cls, path: str | Path) -> BM25Index:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            payload = json.load(f)
        return cls._from_payload(payload)

    @classmethod
    def from_gzip_bytes(cls, data: bytes) -> BM25Index:
        return cls._from_payload(json.loads(gzip.decompress(data).decode("utf-8")))

    @classmethod
    def _from_payload(cls, payload: dict) -> BM25Index:
        if payload.get("format") != INDEX_FORMAT_VERSION:
            raise ValueError("unsupported BM25 index format")
        self = cls()
        idx = self.idx
        # JSON object keys are strings. Wikidata ids are strings already; keep ints if they were ints.
        def key(k: str):
            return int(k) if k.isdigit() else k

        for d in payload["doc_ids"]:
            m = payload["movies"].get(str(d), payload["movies"].get(d))
            idx.docmap[d] = {**m, "description": m.get("intro_preview", "")}
        for d, n in payload["doc_lengths"].items():
            idx.doc_lengths[key(d)] = n
        postings = idx.index
        term_frequencies = idx.term_frequencies
        for d, tf in payload["term_frequencies"].items():
            doc_id = key(d)
            term_frequencies[doc_id] = Counter(tf)
            for term in tf:
                posting = postings.get(term)
                if posting is None:
                    postings[term] = {doc_id}
                else:
                    posting.add(doc_id)
        self.movies = {key(k): v for k, v in payload["movies"].items()}
        idx._avg_doc_length = None
        return self


class VectorSearch(Protocol):
    def search(self, query_vector: list[float], limit: int) -> list[dict]:
        """Return up to limit films, best first, each with id, title and score."""
        ...


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class InMemoryVectorSearch:
    """Exact search over chunk vectors. A film scores its best chunk, as in the old chunked search."""

    def __init__(self, chunks: list[dict], movies: dict) -> None:
        self.chunks = chunks
        self.movies = movies

    def search(self, query_vector: list[float], limit: int) -> list[dict]:
        best: dict = {}
        for ch in self.chunks:
            s = cosine(query_vector, ch["vector"])
            qid = ch["qid"]
            if qid not in best or s > best[qid]:
                best[qid] = s
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [
            {"id": qid, "title": self.movies.get(qid, {}).get("title", ""), "document": "", "score": score}
            for qid, score in ranked
        ]


def hybrid_search(
    query: str,
    bm25: BM25Index,
    vectors: VectorSearch | None = None,
    embed_query: Callable[[str], list[float]] | None = None,
    limit: int = DEFAULT_LIMIT,
    candidates: int = CANDIDATES,
    k: int = RRF_K,
    fusion: str | None = None,
) -> dict:
    """Top `candidates` from BM25 and from vectors, fused with RRF (k=60 by default).

    If vectors or the query embedder are missing or fail, the BM25 ranking is returned alone.
    """
    bm25_results = bm25.search(query, candidates)
    vector_results: list[dict] = []
    mode = "bm25"
    vector_error = None
    if vectors is not None and embed_query is not None:
        try:
            query_vector = embed_query(query)
            combined = getattr(vectors, "search_combined", None)
            if combined is not None:
                vector_results = combined(query_vector, candidates, [str(r["id"]) for r in bm25_results])
            else:
                vector_results = vectors.search(query_vector, candidates)
            mode = "hybrid"
        except Exception as e:  # noqa: BLE001  embeddings down: fall back to keyword results
            vector_error = type(e).__name__
            status = getattr(e, "code", None)
            if isinstance(status, int):
                log.warning("Embedding search failed, falling back to BM25: %s HTTP %d", vector_error, status)
            else:
                log.warning("Embedding search failed, falling back to BM25: %s", vector_error)
    fusion = fusion_mode(fusion)
    if mode == "hybrid":
        if fusion == FUSION_EQUAL:
            fused = rrf_combine_search_results(bm25_results, vector_results, k)
        else:
            fused = weighted_rrf_combine_search_results(
                bm25_results, vector_results, k, semantic_weight=semantic_weight()
            )
    else:
        fused = bm25_results
    results = []
    for r in fused[:limit]:
        movie = bm25.movies.get(r["id"], {})
        results.append({**r, "movie": movie})
    return {
        "query": query,
        "mode": mode,
        "vector_error": vector_error,
        "bm25_candidates": len(bm25_results),
        "vector_candidates": len(vector_results),
        "bm25_ids": [r["id"] for r in bm25_results],
        "vector_ids": [r["id"] for r in vector_results],
        "fusion": fusion if mode == "hybrid" else None,
        "results": results,
    }
