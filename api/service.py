"""Search pipeline: limits, cache, BM25, hosted query embedding, pgvector, RRF, logging."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from concurrent.futures import Future
from datetime import UTC, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import background
from build_index import encode_wikipedia_url
from index import BM25Index, hybrid_search
from lib.rrf import fusion_mode, semantic_weight
from privacy import client_ip, hash_ip, normalize_query, redact
from store import PostgresStore, positive_env

PIPELINE_VERSION = "m1-hybrid-2"
EMBED_MODEL = "@cf/baai/bge-m3"
MAX_QUERY_CHARS = 600
RESULT_LIMIT = 5
PER_MINUTE = 10
PER_DAY = 50
DEFAULT_GLOBAL_DAILY_SEARCHES = 1000
GLOBAL_DAILY_SEARCHES = DEFAULT_GLOBAL_DAILY_SEARCHES
CACHE_TTL = timedelta(days=7)
CACHE_MAX_BYTES = 30 * 1024 * 1024
FEEDBACK_KINDS = {"this_is_the_one", "none_of_these", "picked_movie"}
FEEDBACK_PER_MINUTE = 20
FEEDBACK_PER_DAY = 200
FEEDBACK_PER_SEARCH = 5

_INDEX_CACHE: dict = {}
_INDEX_LOCK = threading.Lock()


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


def load_index(store, version: str | None = None, index_sha: str | None = None) -> BM25Index:
    if version is None:
        version = store.corpus_version()
    signature = (version, index_sha)

    def matches() -> bool:
        return _INDEX_CACHE.get("index") is not None and (
            _INDEX_CACHE.get("signature") == signature
            or (index_sha is None and _INDEX_CACHE.get("version") == version)
        )

    if matches():
        return _INDEX_CACHE["index"]
    with _INDEX_LOCK:
        if matches():
            return _INDEX_CACHE["index"]
        data = store.load_bm25_bytes()
        if not data:
            raise ApiError(503, "The catalog is not loaded yet.")
        index = BM25Index.from_gzip_bytes(data)
        _INDEX_CACHE["version"] = version
        _INDEX_CACHE["signature"] = signature
        _INDEX_CACHE["index"] = index
        return index


def query_digest(query: str) -> str:
    return hashlib.sha256(normalize_query(query).encode("utf-8")).hexdigest()


def cache_context() -> str:
    """Part of the cache key. It includes the fusion mode, so results cached under one fusion
    mode are never served under another."""
    fusion = fusion_mode()
    weight = f":sw{semantic_weight():g}" if fusion != "equal_rrf" else ""
    return f"{PIPELINE_VERSION}:{EMBED_MODEL}:{fusion}{weight}"


def cache_key(query: str, corpus_version: str) -> str:
    raw = (
        f"{query_digest(query)}:{len(corpus_version.encode('utf-8'))}:"
        f"{corpus_version}:{cache_context()}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _window(now: datetime, kind: str) -> datetime:
    if kind == "minute":
        return now.replace(second=0, microsecond=0)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


def check_limits(store, visitor_id: str, ip_hash: str) -> None:
    now = datetime.now(UTC)
    minute, day = _window(now, "minute"), _window(now, "day")
    # Check the IP first, so a blocked client cannot create visitor counter rows.
    for subject in (f"ip:{ip_hash}", f"visitor:{visitor_id}"):
        if store.bump("search_minute", subject, minute) > PER_MINUTE:
            raise ApiError(429, "Too many searches. Please wait a minute and try again.")
        if store.bump("search_day", subject, day) > PER_DAY:
            raise ApiError(429, "Daily search limit reached. Please come back tomorrow.")
    if store.bump("search_day", "global", day) > global_daily_searches():
        raise ApiError(429, "Bingo is busy today. Please come back tomorrow.")


def global_daily_searches() -> int:
    return positive_env("BINGO_GLOBAL_DAILY_SEARCHES", GLOBAL_DAILY_SEARCHES)


def card(movie: dict, result: dict) -> dict:
    intro = movie.get("intro") or movie.get("intro_preview") or ""
    return {
        "id": result["id"],
        "title": movie.get("title") or result.get("title") or "",
        "year": movie.get("year"),
        "languages": movie.get("languages") or [],
        "directors": movie.get("directors") or [],
        "cast": movie.get("cast") or [],
        "intro": intro,
        "wikipedia_url": encode_wikipedia_url(movie["wikipedia_url"]) if movie.get("wikipedia_url") else movie.get("wikipedia_url"),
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
    fast = isinstance(store, PostgresStore)
    index_sha = None
    catalog_revision = None
    if fast:
        now = datetime.now(UTC)
        begin = store.begin_search(
            query_digest(query), cache_context(), visitor_id, ip_hash,
            _window(now, "minute"), _window(now, "day"),
            PER_MINUTE, PER_DAY, global_daily_searches(),
        )
        limit_error = begin.get("limit")
        if limit_error in ("minute", "day"):
            raise ApiError(429, "Too many searches. Please wait a minute and try again."
                           if limit_error == "minute" else
                           "Daily search limit reached. Please come back tomorrow.")
        if limit_error == "global":
            raise ApiError(429, "Bingo is busy today. Please come back tomorrow.")
        corpus_version = begin["corpus_version"]
        index_sha = begin["index_sha"]
        catalog_revision = begin.get("catalog_revision")
        if index_sha is None:
            raise ApiError(503, "The catalog is not loaded yet.")
        key = begin["cache_key"]
        cached = begin.get("cached")
        index = None
    else:
        check_limits(store, visitor_id, ip_hash)
        index = load_index(store)
        corpus_version = store.corpus_version()
        key = cache_key(query, corpus_version)
        cached = None
        try:
            cached = store.cache_get(key)
        except Exception:  # noqa: BLE001  cache failure must not break search
            cached = None
    search_id = str(uuid.uuid4())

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
        vectors = _CombinedVectors(store) if fast else _StoreVectors(store)

        def timed_embed(text: str):
            nonlocal embedding_ms
            t = time.monotonic()
            try:
                return embed(text)
            finally:
                embedding_ms = int((time.monotonic() - t) * 1000)

        query_embed = timed_embed
        if fast and isinstance(store, PostgresStore):
            # Request the embedding while loading or searching the BM25 index.
            pending: Future = Future()

            def fetch_embedding() -> None:
                try:
                    pending.set_result(timed_embed(query))
                except BaseException as e:  # noqa: BLE001
                    pending.set_exception(e)

            threading.Thread(target=fetch_embedding, name="bingo-embedding", daemon=True).start()

            def parallel_embed(text: str):
                return pending.result()

            query_embed = parallel_embed
            try:
                index = load_index(store, corpus_version, index_sha)
            except BaseException:
                # Do not leave the request while its embedding thread is still running.
                pending.exception()
                raise

        out = hybrid_search(query, index, vectors, query_embed, limit=RESULT_LIMIT)
        mode = out["mode"]
        fallback = "bm25" if mode == "bm25" else None
        ids = [r["id"] for r in out["results"]]
        if fast and vectors.movies is not None:
            movies = {i: vectors.movies[str(i)] for i in ids if str(i) in vectors.movies}
        else:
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
        if fallback is None and not fast:
            try:
                store.cache_put(key, "search", payload, CACHE_TTL, CACHE_MAX_BYTES)
            except Exception:  # noqa: BLE001, S110
                pass
    retrieval_ms = int((time.monotonic() - retrieval_started) * 1000)
    latency_ms = int((time.monotonic() - started) * 1000)

    # Cached results from before URL encoding may still contain raw links.
    results = [
        {**r, "wikipedia_url": encode_wikipedia_url(r["wikipedia_url"])}
        if r.get("wikipedia_url") else dict(r)
        for r in payload["results"]
    ]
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
    if fast:
        write_cache = not cached and fallback is None

        def finish() -> None:
            try:
                store.finish_search(
                    row, key if write_cache else None, payload if write_cache else None,
                    CACHE_TTL, CACHE_MAX_BYTES, index_sha, catalog_revision,
                )
            except Exception:
                # Keep the log row even if the combined write fails.
                store.log_search(row)
                raise

        background.submit(finish)
    else:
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
        self.movies: dict | None = None

    def search(self, query_vector, limit):
        return self.store.vector_search(query_vector, limit)


class _CombinedVectors(_StoreVectors):
    def search_combined(self, query_vector, limit, bm25_ids):
        data = self.store.search_with_details(query_vector, limit, bm25_ids)
        self.movies = data["movies"]
        return data["vectors"]


def run_feedback(store, body: dict, headers=None) -> tuple[int, dict]:
    search_id = body.get("search_id")
    kind = body.get("kind")
    if kind not in FEEDBACK_KINDS:
        raise ApiError(400, "Unknown feedback type.")
    try:
        uuid.UUID(str(search_id))
    except (ValueError, TypeError):
        raise ApiError(400, "Missing search id.") from None
    if not store.search_exists(str(search_id)):
        found = False
        if isinstance(store, PostgresStore):
            # The search log may still be written in the background.
            background.flush()
            found = store.search_exists(str(search_id))
        if not found:
            # The search log is not stored while the database is over its size limit.
            if isinstance(store, PostgresStore) and not store.log_writes_allowed():
                return 200, {"ok": True, "saved": False, "matches": []}
            raise ApiError(404, "That search was not found.")
    movie_qid = body.get("movie_id")
    picked_title = body.get("picked_title")
    if kind in ("this_is_the_one", "picked_movie") and not movie_qid and not picked_title:
        raise ApiError(400, "Pick the movie you meant.")
    if picked_title is not None:
        picked_title = redact(str(picked_title))[:200]
    if movie_qid is not None:
        movie_qid = str(movie_qid)[:32]
    salt = os.environ.get("IP_HASH_SALT")
    if not salt:
        raise ApiError(503, "Search is not configured yet.")
    ip_hash = hash_ip(client_ip(headers) if headers is not None else "unknown", salt)
    now = datetime.now(UTC)
    outcome = store.save_feedback_limited(
        str(search_id), kind, movie_qid, picked_title, ip_hash,
        _window(now, "minute"), _window(now, "day"),
        FEEDBACK_PER_MINUTE, FEEDBACK_PER_DAY, FEEDBACK_PER_SEARCH,
    )
    if outcome == "limit":
        raise ApiError(429, "Too much feedback. Please try again later.")
    if outcome == "full":
        raise ApiError(429, "Thanks, this search already has enough feedback.")
    matches = []
    if kind in ("none_of_these", "picked_movie") and picked_title:
        matches = store.find_movies_by_title(picked_title)
    if outcome == "skipped":
        return 200, {"ok": True, "saved": False, "matches": matches}
    return 200, {"ok": True, "matches": matches}
