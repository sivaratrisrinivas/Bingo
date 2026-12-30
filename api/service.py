"""Search pipeline: limits, cache, BM25, hosted query embedding, pgvector, RRF, logging."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from index import BM25Index, hybrid_search
from privacy import client_ip, hash_ip, normalize_query, redact

PIPELINE_VERSION = "m1-hybrid-2"
EMBED_MODEL = "@cf/baai/bge-m3"
MAX_QUERY_CHARS = 600
RESULT_LIMIT = 5
PER_MINUTE = 10
PER_DAY = 50
GLOBAL_DAILY_SEARCHES = 5000
CACHE_TTL = timedelta(days=7)
CACHE_MAX_BYTES = 30 * 1024 * 1024
FEEDBACK_KINDS = {"this_is_the_one", "none_of_these", "picked_movie"}

_INDEX_CACHE: dict = {}


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def cloudflare_embed_query(text: str) -> list[float]:
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not account or not token:
        raise RuntimeError("Cloudflare embeddings are not configured")
    req = urllib.request.Request(
        f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{EMBED_MODEL}",
        data=json.dumps({"text": [text]}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=6) as resp:
        data = json.loads(resp.read().decode())
    if not data.get("success", True):
        raise RuntimeError("Cloudflare returned an error")
    return data["result"]["data"][0]


def load_index(store) -> BM25Index:
    version = store.corpus_version()
    cached = _INDEX_CACHE.get("index")
    if cached and _INDEX_CACHE.get("version") == version:
        return cached
    data = store.load_bm25_bytes()
    if not data:
        raise ApiError(503, "The catalog is not loaded yet.")
    path = Path(tempfile.gettempdir()) / "bingo_bm25_index.json.gz"
    path.write_bytes(data)
    index = BM25Index.from_json_gz(path)
    _INDEX_CACHE["index"] = index
    _INDEX_CACHE["version"] = version
    return index


def cache_key(query: str, corpus_version: str) -> str:
    raw = json.dumps(
        {
            "q": normalize_query(query),
            "corpus": corpus_version,
            "pipeline": PIPELINE_VERSION,
            "embedding": EMBED_MODEL,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _window(now: datetime, kind: str) -> datetime:
    if kind == "minute":
        return now.replace(second=0, microsecond=0)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def check_limits(store, visitor_id: str, ip_hash: str) -> None:
    now = datetime.now(UTC)
    minute, day = _window(now, "minute"), _window(now, "day")
    for subject in (f"visitor:{visitor_id}", f"ip:{ip_hash}"):
        if store.bump("search_minute", subject, minute) > PER_MINUTE:
            raise ApiError(429, "Too many searches. Please wait a minute and try again.")
        if store.bump("search_day", subject, day) > PER_DAY:
            raise ApiError(429, "Daily search limit reached. Please come back tomorrow.")
    if store.bump("search_day", "global", day) > GLOBAL_DAILY_SEARCHES:
        raise ApiError(429, "Bingo is busy today. Please come back tomorrow.")


def card(movie: dict, result: dict) -> dict:
    intro = movie.get("intro") or ""
    return {
        "id": result["id"],
        "title": movie.get("title") or result.get("title") or "",
        "year": movie.get("year"),
        "languages": movie.get("languages") or [],
        "directors": movie.get("directors") or [],
        "cast": movie.get("cast") or [],
        "intro": intro,
        "wikipedia_url": movie.get("wikipedia_url"),
    }


def run_search(store, body: dict, headers, embed_query=None, tracer=None) -> tuple[int, dict]:
    started = time.monotonic()
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ApiError(400, "Type something you remember about the movie.")
    query = query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise ApiError(400, f"Please keep your description under {MAX_QUERY_CHARS} characters.")
    visitor_id = str(body.get("visitor_id") or "")[:64] or "anonymous"
    opt_out = bool(body.get("opt_out"))
    referral = str(body.get("ref") or "")[:64] or None

    salt = os.environ.get("IP_HASH_SALT")
    if not salt:
        raise ApiError(503, "Search is not configured yet.")
    ip_hash = hash_ip(client_ip(headers), salt)
    check_limits(store, visitor_id, ip_hash)

    index = load_index(store)
    corpus_version = store.corpus_version()
    key = cache_key(query, corpus_version)
    search_id = str(uuid.uuid4())

    cached = None
    try:
        cached = store.cache_get(key)
    except Exception:  # noqa: BLE001  cache failure must not break search
        cached = None

    embedding_ms = None
    retrieval_started = time.monotonic()
    if cached:
        payload = dict(cached)
        mode = payload.get("mode", "hybrid")
        fallback = None
        bm25_ids = list(payload.get("bm25_ids", []))
        vector_ids = list(payload.get("vector_ids", []))
    else:
        embed = embed_query or cloudflare_embed_query
        vectors = _StoreVectors(store)

        def timed_embed(text: str):
            nonlocal embedding_ms
            t = time.monotonic()
            try:
                return embed(text)
            finally:
                embedding_ms = int((time.monotonic() - t) * 1000)

        out = hybrid_search(query, index, vectors, timed_embed, limit=RESULT_LIMIT)
        mode = out["mode"]
        fallback = "bm25" if mode == "bm25" else None
        ids = [r["id"] for r in out["results"]]
        movies = store.movies(ids)
        if not movies:
            movies = {i: index.movies.get(i, {}) for i in ids}
        # Candidate lists are kept in the cache so a cached response logs the same candidates.
        bm25_ids = [str(i) for i in out["bm25_ids"]]
        vector_ids = [str(i) for i in out["vector_ids"]]
        payload = {
            "mode": mode,
            "results": [card(movies.get(r["id"], r.get("movie", {})), r) for r in out["results"]],
            "bm25_ids": bm25_ids,
            "vector_ids": vector_ids,
        }
        if fallback is None:
            try:
                store.cache_put(key, "search", payload, CACHE_TTL, CACHE_MAX_BYTES)
            except Exception:  # noqa: BLE001, S110
                pass
    retrieval_ms = int((time.monotonic() - retrieval_started) * 1000)
    latency_ms = int((time.monotonic() - started) * 1000)

    results = payload["results"]
    row = {
        "id": search_id,
        "visitor_id": visitor_id,
        "ip_hash": ip_hash,
        "referral": referral,
        "query_text": None if opt_out else redact(query),
        "text_logging_opt_out": opt_out,
        "corpus_version": corpus_version,
        "pipeline_version": PIPELINE_VERSION,
        "mode": mode,
        "bm25_ids": bm25_ids,
        "vector_ids": vector_ids,
        "result_ids": [r["id"] for r in results],
        "cache_hit": bool(cached),
        "fallback": fallback,
        "error": None,
        "embedding_model": EMBED_MODEL,
        "latency_ms": latency_ms,
        "embedding_ms": embedding_ms,
        "retrieval_ms": retrieval_ms,
        "result_count": len(results),
    }
    try:
        store.log_search(row)
    except Exception:  # noqa: BLE001, S110  logging failure must not break search
        pass
    if tracer is not None:
        try:
            tracer.trace(
                "search",
                search_id,
                {
                    "mode": mode,
                    "cache_hit": bool(cached),
                    "fallback": fallback,
                    "latency_ms": latency_ms,
                    "corpus_version": corpus_version,
                    "pipeline_version": PIPELINE_VERSION,
                },
                input_data=None if opt_out else redact(query),
                output_data=[r["id"] for r in results],
            )
        except Exception:  # noqa: BLE001, S110
            pass
    return 200, {
        "search_id": search_id,
        "mode": mode,
        "cache_hit": bool(cached),
        "results": results,
    }


class _StoreVectors:
    def __init__(self, store) -> None:
        self.store = store

    def search(self, query_vector, limit):
        return self.store.vector_search(query_vector, limit)


def run_feedback(store, body: dict) -> tuple[int, dict]:
    search_id = body.get("search_id")
    kind = body.get("kind")
    if kind not in FEEDBACK_KINDS:
        raise ApiError(400, "Unknown feedback type.")
    try:
        uuid.UUID(str(search_id))
    except (ValueError, TypeError):
        raise ApiError(400, "Missing search id.") from None
    if not store.search_exists(str(search_id)):
        raise ApiError(404, "That search was not found.")
    movie_qid = body.get("movie_id")
    picked_title = body.get("picked_title")
    if kind in ("this_is_the_one", "picked_movie") and not movie_qid and not picked_title:
        raise ApiError(400, "Pick the movie you meant.")
    if picked_title is not None:
        picked_title = redact(str(picked_title))[:200]
    if movie_qid is not None:
        movie_qid = str(movie_qid)[:32]
    store.save_feedback(str(search_id), kind, movie_qid, picked_title)
    matches = []
    if kind in ("none_of_these", "picked_movie") and picked_title:
        matches = store.find_movies_by_title(picked_title)
    return 200, {"ok": True, "matches": matches}
