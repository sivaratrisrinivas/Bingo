"""Read-only vector search against the live database, using the app's own store methods."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from store import PostgresStore


class ReadOnlyStore(PostgresStore):
    """PostgresStore whose every query runs in a read-only transaction."""

    def _acquire(self):
        conn, reused = super()._acquire()
        conn.read_only = True
        return conn, reused

    def _query(self, sql: str, params=(), binary: bool = False) -> list[tuple]:
        if not sql.lstrip().upper().startswith("SELECT "):
            raise RuntimeError("evaluation database access is read-only")
        conn, _reused = self._acquire()
        discard = False
        try:
            with conn.transaction():
                conn.execute("SET TRANSACTION READ ONLY")
                with (conn.cursor(binary=True) if binary else conn.cursor()) as cur:
                    cur.execute(sql, params)
                    return cur.fetchall() if cur.description is not None else []
        except BaseException:
            discard = conn.closed
            raise
        finally:
            self._release(conn, discard=discard)

    def close(self) -> None:
        with self._lock:
            while self._idle:
                item = self._idle.pop()
                conn = item[0] if isinstance(item, tuple) else item
                conn.close()


def get_dsn(path: str = "") -> str:
    dsn = Path(path).read_text().strip() if path else os.environ.get("SUPABASE_DB_URL", "")
    if not dsn:
        raise RuntimeError("set SUPABASE_DB_URL or pass --db-url-file")
    return dsn


def verify_db(store: ReadOnlyStore, chunks: list[dict], index_path: Path, model: str) -> dict:
    rows = store._query(
        "SELECT chunk_id, content_hash, embedded_hash, embedding_model, embedding IS NOT NULL "
        "FROM bingo.movie_chunks"
    )
    db = {r[0]: r for r in rows}
    missing = sum(1 for c in chunks if c["chunk_id"] not in db or not db[c["chunk_id"]][4])
    stale = sum(
        1 for c in chunks
        if c["chunk_id"] in db and db[c["chunk_id"]][4]
        and (db[c["chunk_id"]][1] != c["content_hash"] or db[c["chunk_id"]][2] != c["content_hash"]
             or db[c["chunk_id"]][3] != model)
    )
    extra = len(set(db) - {c["chunk_id"] for c in chunks})
    artifacts = store._query("SELECT corpus_version, sha256 FROM bingo.artifacts WHERE name = %s",
                             ("bm25_index.json.gz",))
    local_sha = hashlib.sha256(index_path.read_bytes()).hexdigest()
    if not artifacts:
        raise RuntimeError("live database has no BM25 index")
    corpus, live_sha = artifacts[0]
    info = {
        "source": "bingo.search_with_details -> bingo.match_movies",
        "database_chunks": len(db),
        "database_embedded": sum(1 for r in rows if r[4]),
        "local_chunks": len(chunks),
        "missing": missing,
        "stale": stale,
        "extra": extra,
        "corpus_version": corpus,
        "bm25_index_sha256": local_sha,
        "live_bm25_index_sha256": live_sha,
        "read_only": True,
    }
    if missing or stale or extra:
        raise RuntimeError(f"database embeddings do not match the local corpus: missing {missing}, stale {stale}, extra {extra}")
    if live_sha != local_sha:
        raise RuntimeError("local BM25 index differs from the live database index")
    return info


class LiveVectors:
    """Duck-typed adapter that calls the same combined SQL function as the app."""

    def __init__(self, store: ReadOnlyStore) -> None:
        self.store = store

    def search(self, query_vector: list[float], limit: int) -> list[dict]:
        return self.search_combined(query_vector, limit, [])

    def search_combined(self, query_vector: list[float], limit: int, bm25_ids: list[str]) -> list[dict]:
        last = None
        for _ in range(2):
            try:
                return self.store.search_with_details(query_vector, limit, bm25_ids)["vectors"]
            except Exception as e:  # noqa: BLE001
                last = type(e).__name__
        # Do not include the driver message, which can contain connection details.
        raise RuntimeError(f"database vector search failed ({last})") from None
