"""Database access for the search function. Postgres in schema bingo, or an in-memory fake for tests."""

from __future__ import annotations

import gzip
import json
import logging
import os
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta

log = logging.getLogger(__name__)

BM25_ARTIFACT = "bm25_index.json.gz"
EXPLANATION_CLAIM_SECONDS = 30
MAX_IDLE_SECONDS = 60
DB_SIZE_CHECK_SECONDS = 60
DEFAULT_DB_WRITE_LIMIT_BYTES = 400 * 1024 * 1024


def positive_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number of bytes or requests") from None
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def _connection_lost(error: BaseException, conn, psycopg) -> bool:
    if not isinstance(error, (psycopg.OperationalError, psycopg.InterfaceError)):
        return False
    state = getattr(error, "sqlstate", None)
    if state:
        # 08000-class errors are connection failures. 57P01, 57P02, 57P03 and 57P05 end the session.
        return state.startswith("08") and state != "08007" or state in {"57P01", "57P02", "57P03", "57P05"}
    return bool(conn.closed)


def _now() -> datetime:
    return datetime.now(UTC)


class PostgresStore:
    def __init__(self, dsn: str | None = None) -> None:
        self.dsn = dsn or os.environ.get("SUPABASE_DB_URL")
        if not self.dsn:
            raise RuntimeError("SUPABASE_DB_URL is not set")
        # Vercel and the local HTTP server can use a new thread for each request.
        # Share idle connections across those threads instead of reconnecting.
        self._lock = threading.Lock()
        self._idle: list = []  # (connection, released_at)
        self._size_lock = threading.Lock()
        self._size_checked_at: float | None = None
        self._skip_logs = False

    def _connect(self):
        import psycopg

        # Transaction pooler: no server-side prepared statements.
        return psycopg.connect(self.dsn, prepare_threshold=None, connect_timeout=10, autocommit=True)

    def _acquire(self):
        while True:
            with self._lock:
                item = self._idle.pop() if self._idle else None
            if item is None:
                return self._connect(), False
            conn, released_at = item
            # Supabase can close a connection while a frozen instance is idle.
            if not conn.closed and time.monotonic() - released_at < MAX_IDLE_SECONDS:
                return conn, True
            conn.close()

    def _release(self, conn, discard: bool = False) -> None:
        if discard or conn.closed:
            conn.close()
            return
        with self._lock:
            if len(self._idle) < 3:
                self._idle.append((conn, time.monotonic()))
                return
        conn.close()

    def _query(self, sql: str, params=(), binary: bool = False) -> list[tuple]:
        import psycopg

        for attempt in (0, 1):
            conn, reused = self._acquire()
            discard = False
            try:
                with (conn.cursor(binary=True) if binary else conn.cursor()) as cur:
                    cur.execute(sql, params)
                    if cur.description is None:
                        return []
                    return cur.fetchall()
            except BaseException as e:
                lost = _connection_lost(e, conn, psycopg)
                if lost or conn.closed or not isinstance(e, Exception):
                    discard = True
                # Retry only when a reused connection was actually lost, never for canceled queries.
                if attempt == 0 and reused and lost:
                    continue
                raise
            finally:
                self._release(conn, discard)
        raise RuntimeError("unreachable")

    def load_bm25_bytes(self) -> bytes | None:
        rows = self._query("SELECT content FROM bingo.artifacts WHERE name = %s", (BM25_ARTIFACT,), binary=True)
        return bytes(rows[0][0]) if rows else None

    def corpus_version(self) -> str:
        rows = self._query("SELECT corpus_version FROM bingo.artifacts WHERE name = %s", (BM25_ARTIFACT,))
        return (rows[0][0] if rows and rows[0][0] else "unknown")

    def begin_search(self, query_digest: str, context: str, visitor_id: str, ip_hash: str,
                     minute: datetime, day: datetime, per_minute: int, per_day: int,
                     global_daily: int) -> dict:
        rows = self._query(
            "SELECT bingo.begin_search(%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (query_digest, context, visitor_id, ip_hash, minute, day, per_minute, per_day, global_daily),
        )
        value = rows[0][0]
        return value if isinstance(value, dict) else json.loads(value)

    def search_with_details(self, vector: list[float], limit: int, extra_ids: list[str]) -> dict:
        literal = "[" + ",".join(repr(float(x)) for x in vector) + "]"
        rows = self._query(
            "SELECT bingo.search_with_details(%s::extensions.halfvec, %s, %s::text[])",
            (literal, limit, [str(i) for i in extra_ids]),
        )
        value = rows[0][0]
        return value if isinstance(value, dict) else json.loads(value)

    def _claim_size_check(self) -> bool:
        now = time.monotonic()
        with self._size_lock:
            if self._size_checked_at is None or now - self._size_checked_at >= DB_SIZE_CHECK_SECONDS:
                self._size_checked_at = now
                return True
            return False

    def _record_size(self, size, limit: int) -> None:
        if size is not None:
            with self._size_lock:
                self._skip_logs = int(size) > limit

    def log_writes_allowed(self) -> bool:
        """Stop storing search logs and feedback when the database is too large. Search itself continues."""
        limit = positive_env("BINGO_DB_WRITE_LIMIT_BYTES", DEFAULT_DB_WRITE_LIMIT_BYTES)
        if self._claim_size_check():
            rows = self._query("SELECT pg_database_size(current_database())")
            self._record_size(rows[0][0], limit)
        return not self._skip_logs

    def finish_search(self, row: dict, cache_key: str | None, cache_value: dict | None,
                      ttl: timedelta, max_bytes: int, index_sha: str | None,
                      catalog_revision: str | None = None) -> None:
        payload = json.dumps(cache_value, ensure_ascii=False) if cache_key is not None else None
        limit = positive_env("BINGO_DB_WRITE_LIMIT_BYTES", DEFAULT_DB_WRITE_LIMIT_BYTES)
        check = self._claim_size_check()
        # The size check rides along with this background write, so it adds no database round trip.
        rows = self._query(
            "SELECT bingo.finish_search(%s::jsonb, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                json.dumps(row, ensure_ascii=False), cache_key, payload,
                len(payload.encode()) if payload is not None else 0,
                int(ttl.total_seconds()), max_bytes, index_sha, catalog_revision,
                not self._skip_logs, check, limit,
            ),
        )
        if check and rows:
            self._record_size(rows[0][0], limit)

    def vector_search(self, vector: list[float], limit: int) -> list[dict]:
        literal = "[" + ",".join(repr(float(x)) for x in vector) + "]"
        rows = self._query(
            "SELECT m.qid, m.title, r.distance FROM bingo.match_movies(%s::extensions.halfvec, %s) r "
            "JOIN bingo.movies m ON m.qid = r.qid ORDER BY r.distance",
            (literal, limit),
        )
        return [{"id": q, "title": t, "document": "", "score": 1.0 - float(d)} for q, t, d in rows]

    def movies(self, qids: list[str]) -> dict[str, dict]:
        if not qids:
            return {}
        rows = self._query(
            'SELECT qid, title, year, languages, directors, "cast", intro_first_paragraph, wikipedia_url '
            "FROM bingo.movies WHERE qid = ANY(%s)",
            (list(qids),),
        )
        return {
            q: {
                "id": q,
                "title": title,
                "year": year,
                "languages": languages,
                "directors": directors,
                "cast": cast,
                "intro": intro,
                "wikipedia_url": url,
            }
            for q, title, year, languages, directors, cast, intro, url in rows
        }

    def movie_chunks(self, qid: str) -> list[dict]:
        rows = self._query(
            "SELECT chunk_index, text FROM bingo.movie_chunks WHERE qid = %s ORDER BY chunk_index",
            (qid,),
        )
        return [{"chunk_index": idx, "text": text} for idx, text in rows]

    def bump(self, scope: str, subject: str, window_start: datetime, by: int = 1) -> int:
        rows = self._query("SELECT bingo.bump_counter(%s, %s, %s, %s)", (scope, subject, window_start, by))
        return int(rows[0][0])

    def cache_get(self, key: str) -> dict | None:
        rows = self._query(
            "UPDATE bingo.cache SET last_hit_at = now() WHERE key = %s AND expires_at > now() RETURNING value",
            (key,),
        )
        if not rows:
            return None
        value = rows[0][0]
        return value if isinstance(value, dict) else json.loads(value)

    def cache_put(self, key: str, kind: str, value: dict, ttl: timedelta, max_bytes: int) -> None:
        payload = json.dumps(value, ensure_ascii=False)
        self._query(
            "INSERT INTO bingo.cache (key, kind, value, size_bytes, expires_at) VALUES (%s, %s, %s::jsonb, %s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, kind = EXCLUDED.kind, "
            "size_bytes = EXCLUDED.size_bytes, created_at = now(), expires_at = EXCLUDED.expires_at",
            (key, kind, payload, len(payload.encode()), _now() + ttl),
        )
        self._query("DELETE FROM bingo.cache WHERE expires_at <= now()")
        self._query(
            "DELETE FROM bingo.cache WHERE key IN ("
            "  SELECT key FROM (SELECT key, sum(size_bytes) OVER (ORDER BY created_at DESC) AS running "
            "  FROM bingo.cache) s WHERE s.running > %s)",
            (max_bytes,),
        )

    def log_search(self, row: dict) -> None:
        cols = [
            "id", "visitor_id", "ip_hash", "referral", "query_text", "text_logging_opt_out", "corpus_version",
            "pipeline_version", "mode", "bm25_ids", "vector_ids", "result_ids", "cache_hit", "fallback", "error",
            "embedding_model", "latency_ms", "embedding_ms", "retrieval_ms", "result_count",
        ]
        if not self.log_writes_allowed():
            return
        values = [row.get(c) for c in cols]
        placeholders = ", ".join(["%s"] * len(cols))
        self._query(
            f"INSERT INTO bingo.searches ({', '.join(cols)}) VALUES ({placeholders}) ON CONFLICT (id) DO NOTHING",
            values,
        )

    def search_exists(self, search_id: str) -> bool:
        return bool(self._query("SELECT 1 FROM bingo.searches WHERE id = %s", (search_id,)))

    def get_search_for_explain(self, search_id: str) -> dict | None:
        rows = self._query(
            "SELECT query_text, text_logging_opt_out, result_ids, visitor_id, explanation, explanation_source, "
            "explanation_fallback_reason, "
            "(explanation_source = 'pending' AND (explanation_claimed_at IS NULL OR "
            "explanation_claimed_at <= clock_timestamp() - make_interval(secs => %s))) "
            "FROM bingo.searches WHERE id = %s",
            (EXPLANATION_CLAIM_SECONDS, search_id),
        )
        if not rows:
            return None
        q, opt, ids, visitor, text, source, reason, stale = rows[0]
        return {
            "query_text": q,
            "text_logging_opt_out": bool(opt),
            "result_ids": list(ids or []),
            "visitor_id": visitor,
            "explanation": text,
            "explanation_source": source,
            "explanation_fallback_reason": reason,
            "explanation_claim_stale": bool(stale),
        }

    def claim_search_explanation(self, search_id: str) -> datetime | None:
        """Reserve the explanation slot. A pending claim older than 30 seconds can be reclaimed.

        Returns the claim time, which later writes use to make sure they belong to this claim.
        """
        rows = self._query(
            "UPDATE bingo.searches SET explanation_source = 'pending', explanation_claimed_at = clock_timestamp() "
            "WHERE id = %s AND (explanation_source IS NULL OR (explanation_source = 'pending' AND "
            "(explanation_claimed_at IS NULL OR explanation_claimed_at <= clock_timestamp() - make_interval(secs => %s)))) "
            "RETURNING explanation_claimed_at",
            (search_id, EXPLANATION_CLAIM_SECONDS),
        )
        return rows[0][0] if rows else None

    def update_search_explanation(self, search_id: str, meta: dict, claimed_at: datetime | None = None) -> None:
        condition = "id = %s AND (explanation_source IS NULL OR explanation_source = 'pending')"
        match: tuple = (search_id,)
        if claimed_at is not None:
            condition = "id = %s AND explanation_source = 'pending' AND explanation_claimed_at = %s"
            match = (search_id, claimed_at)
        reason = "write_guard"
        try:
            if self.log_writes_allowed():
                self._query(
                    "UPDATE bingo.searches SET "
                    "explanation = %s, explanation_source = %s, explanation_model = %s, "
                    "explanation_input_tokens = %s, explanation_output_tokens = %s, "
                    "explanation_cost_usd = %s, explanation_list_cost_usd = %s, "
                    "explanation_price_version = %s, explanation_fallback_reason = %s, "
                    "explanation_ms = %s, explanation_claimed_at = NULL "
                    "WHERE " + condition,
                    (
                        meta.get("explanation"),
                        meta.get("explanation_source"),
                        meta.get("explanation_model"),
                        meta.get("explanation_input_tokens"),
                        meta.get("explanation_output_tokens"),
                        meta.get("explanation_cost_usd"),
                        meta.get("explanation_list_cost_usd"),
                        meta.get("explanation_price_version"),
                        meta.get("explanation_fallback_reason"),
                        meta.get("explanation_ms"),
                        *match,
                    ),
                )
                return
        except Exception as e:  # noqa: BLE001
            log.warning("Explanation log write failed: %s", type(e).__name__)
            reason = "log_write_failed"

        # Do not store the generated text, but finish this pending claim so it is not stuck.
        # If this also fails, the claim can be reclaimed after EXPLANATION_CLAIM_SECONDS.
        cleanup = "id = %s AND explanation_source = 'pending'"
        cleanup_match: tuple = (search_id,)
        if claimed_at is not None:
            cleanup += " AND explanation_claimed_at = %s"
            cleanup_match = (search_id, claimed_at)
        try:
            self._query(
                "UPDATE bingo.searches SET explanation = NULL, explanation_source = 'retrieval', "
                "explanation_fallback_reason = %s, explanation_claimed_at = NULL WHERE " + cleanup,
                (reason, *cleanup_match),
            )
        except Exception as e:  # noqa: BLE001
            log.warning("Explanation claim cleanup failed: %s", type(e).__name__)

    def save_feedback(self, search_id: str, kind: str, movie_qid: str | None, picked_title: str | None) -> None:
        if not self.log_writes_allowed():
            return
        request_id = uuid.uuid4()
        self._query(
            "INSERT INTO bingo.feedback (search_id, kind, movie_qid, picked_title, request_id) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (request_id) DO NOTHING",
            (search_id, kind, movie_qid, picked_title, request_id),
        )

    def save_feedback_limited(self, search_id: str, kind: str, movie_qid: str | None, picked_title: str | None,
                              ip_hash: str, minute: datetime, day: datetime, per_minute: int, per_day: int,
                              max_per_search: int) -> str:
        if not self.log_writes_allowed():
            return "skipped"
        # The same id is reused if the query is retried after a lost connection.
        request_id = uuid.uuid4()
        rows = self._query(
            "SELECT bingo.save_feedback(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (search_id, kind, movie_qid, picked_title, ip_hash, minute, day, per_minute, per_day,
             max_per_search, request_id),
        )
        return rows[0][0]

    def find_movies_by_title(self, text: str, limit: int = 5) -> list[dict]:
        rows = self._query(
            "SELECT qid, title, year FROM bingo.movies WHERE title ILIKE %s OR %s = ANY(alt_titles) "
            "ORDER BY sitelinks DESC NULLS LAST LIMIT %s",
            (text, text, limit),
        )
        return [{"id": q, "title": t, "year": y} for q, t, y in rows]


class MemoryStore:
    """In-memory stand-in with the same methods, for tests."""

    def __init__(self, bm25_bytes: bytes | None = None, movies: dict | None = None, vectors: list | None = None,
                 corpus_version: str = "test") -> None:
        self.bm25_bytes = bm25_bytes
        self.movie_rows = movies or {}
        self.vectors = vectors or []
        self._corpus_version = corpus_version
        self.counters: dict = {}
        self.cache: dict = {}
        self.searches: dict = {}
        self.feedback: list = []
        self.fail_vectors = False

    def load_bm25_bytes(self):
        return self.bm25_bytes

    def corpus_version(self):
        return self._corpus_version

    def vector_search(self, vector, limit):
        if self.fail_vectors:
            raise RuntimeError("vector search down")
        from index import cosine

        best: dict = {}
        for ch in self.vectors:
            s = cosine(vector, ch["vector"])
            if ch["qid"] not in best or s > best[ch["qid"]]:
                best[ch["qid"]] = s
        ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:limit]
        return [
            {"id": q, "title": self.movie_rows.get(q, {}).get("title", ""), "document": "", "score": s}
            for q, s in ranked
        ]

    def movies(self, qids):
        return {q: self.movie_rows[q] for q in qids if q in self.movie_rows}

    def movie_chunks(self, qid):
        return list(getattr(self, "chunk_rows", {}).get(qid, []))

    def bump(self, scope, subject, window_start, by=1):
        key = (scope, subject, window_start)
        self.counters[key] = self.counters.get(key, 0) + by
        return self.counters[key]

    def cache_get(self, key):
        item = self.cache.get(key)
        if not item or item["expires_at"] <= time.time():
            return None
        return item["value"]

    def cache_put(self, key, kind, value, ttl, max_bytes):
        self.cache[key] = {
            "kind": kind,
            "value": json.loads(json.dumps(value)),
            "expires_at": time.time() + ttl.total_seconds(),
            "created": time.time(),
            "size": len(json.dumps(value).encode()),
        }
        total = 0
        for k, item in sorted(self.cache.items(), key=lambda kv: kv[1]["created"], reverse=True):
            total += item["size"]
            if total > max_bytes:
                self.cache.pop(k, None)

    def log_search(self, row):
        self.searches.setdefault(row["id"], dict(row))

    def search_exists(self, search_id):
        return search_id in self.searches

    def get_search_for_explain(self, search_id):
        row = self.searches.get(search_id)
        if row is None:
            return None
        claimed = row.get("explanation_claimed_at")
        return {
            "query_text": row.get("query_text"),
            "text_logging_opt_out": bool(row.get("text_logging_opt_out")),
            "result_ids": list(row.get("result_ids") or []),
            "visitor_id": row.get("visitor_id"),
            "explanation": row.get("explanation"),
            "explanation_source": row.get("explanation_source"),
            "explanation_fallback_reason": row.get("explanation_fallback_reason"),
            "explanation_claim_stale": row.get("explanation_source") == "pending"
            and (claimed is None or time.time() - claimed >= EXPLANATION_CLAIM_SECONDS),
        }

    def claim_search_explanation(self, search_id):
        row = self.searches.get(search_id)
        current = self.get_search_for_explain(search_id)
        if row is None or current is None:
            return None
        if row.get("explanation_source") is not None and not current["explanation_claim_stale"]:
            return None
        row["explanation_source"] = "pending"
        row["explanation_claimed_at"] = time.time()
        return row["explanation_claimed_at"]

    def update_search_explanation(self, search_id, meta, claimed_at=None):
        row = self.searches.get(search_id)
        if row is None or row.get("explanation_source") not in (None, "pending"):
            return
        if claimed_at is not None and (
            row.get("explanation_source") != "pending" or row.get("explanation_claimed_at") != claimed_at
        ):
            return
        row.update({
            "explanation": meta.get("explanation"),
            "explanation_source": meta.get("explanation_source"),
            "explanation_model": meta.get("explanation_model"),
            "explanation_input_tokens": meta.get("explanation_input_tokens"),
            "explanation_output_tokens": meta.get("explanation_output_tokens"),
            "explanation_cost_usd": meta.get("explanation_cost_usd"),
            "explanation_list_cost_usd": meta.get("explanation_list_cost_usd"),
            "explanation_price_version": meta.get("explanation_price_version"),
            "explanation_fallback_reason": meta.get("explanation_fallback_reason"),
            "explanation_ms": meta.get("explanation_ms"),
            "explanation_claimed_at": None,
        })

    def save_feedback(self, search_id, kind, movie_qid, picked_title):
        self.feedback.append(
            {"search_id": search_id, "kind": kind, "movie_qid": movie_qid, "picked_title": picked_title}
        )

    def save_feedback_limited(self, search_id, kind, movie_qid, picked_title, ip_hash, minute, day,
                              per_minute, per_day, max_per_search):
        if self.bump("feedback_minute", f"ip:{ip_hash}", minute) > per_minute:
            return "limit"
        if self.bump("feedback_day", f"ip:{ip_hash}", day) > per_day:
            return "limit"
        if sum(1 for f in self.feedback if f["search_id"] == search_id) >= max_per_search:
            return "full"
        self.save_feedback(search_id, kind, movie_qid, picked_title)
        return "ok"

    def find_movies_by_title(self, text, limit=5):
        t = text.casefold()
        out = [{"id": q, "title": m["title"], "year": m.get("year")} for q, m in self.movie_rows.items()
               if t in m["title"].casefold()]
        return out[:limit]


def gunzip_json(data: bytes) -> dict:
    return json.loads(gzip.decompress(data).decode("utf-8"))
