#!/usr/bin/env python3
"""Embed only missing or stale vectors in bingo.movie_chunks with Cloudflare Workers AI.

Needs SUPABASE_DB_URL, CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.
Each batch is committed separately, so running the script again resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime

MODEL = "@cf/baai/bge-m3"
DIM = 1024
NEURONS_PER_MILLION_TOKENS = 1075
QUOTA_CODES = {3036, 4006}
METADATA = "embeddings_metadata.json"

MISSING = "(embedding IS NULL OR embedded_hash IS DISTINCT FROM content_hash)"


class QuotaExceeded(RuntimeError):
    pass


class RequestTooLarge(RuntimeError):
    pass


def is_quota_error(status: int, payload: dict | str) -> bool:
    text = json.dumps(payload) if not isinstance(payload, str) else payload
    codes = set()
    if isinstance(payload, dict):
        for err in payload.get("errors") or []:
            if isinstance(err, dict):
                try:
                    codes.add(int(err.get("code")))
                except (TypeError, ValueError):
                    pass
    lower = text.lower()
    return (
        status == 402
        or bool(codes & QUOTA_CODES)
        or any(s in lower for s in ("daily free allocation", "daily allocation", "neurons quota", "quota exceeded",
                                      "exceeded your", "insufficient credits", "account limited"))
    )


def parse_error(raw: bytes) -> dict | str:
    text = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else text
    except json.JSONDecodeError:
        return text


def safe(message: object) -> str:
    text = str(message)
    for name in ("CLOUDFLARE_API_TOKEN", "SUPABASE_DB_URL", "IP_HASH_SALT"):
        value = os.environ.get(name)
        if value:
            text = text.replace(value, "[redacted]")
    return text[:800]


def request_embeddings(texts: list[str], max_attempts: int = 7, sleep=time.sleep) -> tuple[list[list[float]], dict]:
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    token = os.environ["CLOUDFLARE_API_TOKEN"]
    url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{MODEL}"
    body = json.dumps({"text": texts}, ensure_ascii=False).encode("utf-8")
    for attempt in range(max_attempts):
        req = urllib.request.Request(
            url, data=body, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        )
        retry_after = None
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
                header_neurons = resp.headers.get("cf-ai-neurons")
        except urllib.error.HTTPError as e:
            err = parse_error(e.read())
            detail = safe(f"Cloudflare HTTP {e.code}: {json.dumps(err) if not isinstance(err, str) else err}")
            if is_quota_error(e.code, err):
                raise QuotaExceeded(detail) from None
            if e.code == 413:
                raise RequestTooLarge(detail) from None
            if e.code == 400 and any(s in detail.lower() for s in ("max items", "too many", "batch size", "maximum", "max context")):
                raise RequestTooLarge(detail) from None
            if e.code not in (408, 429) and not 500 <= e.code < 600:
                raise RuntimeError(detail) from None
            if attempt == max_attempts - 1:
                raise RuntimeError(detail) from None
            retry_after = e.headers.get("Retry-After") if e.headers else None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            detail = safe(f"Cloudflare connection error: {type(e).__name__}: {e}")
            if attempt == max_attempts - 1:
                raise RuntimeError(detail) from None
        else:
            if not data.get("success", True):
                if is_quota_error(200, data):
                    raise QuotaExceeded(safe(json.dumps(data.get("errors"))))
                raise RuntimeError(safe(f"Cloudflare error: {json.dumps(data.get('errors'))}"))
            result = data.get("result") or {}
            vectors = result.get("data")
            if not isinstance(vectors, list) or len(vectors) != len(texts):
                raise RuntimeError("Cloudflare returned a different number of vectors than requested")
            for v in vectors:
                if not isinstance(v, list) or len(v) != DIM or not all(
                    isinstance(x, (int, float)) and math.isfinite(x) for x in v
                ):
                    raise RuntimeError(f"Cloudflare returned an invalid vector; expected {DIM} finite values")
            usage = dict(result.get("meta") or {})
            tokens = usage.get("cost_metric_value_1") if usage.get("cost_metric_name_1") == "input_tokens" else None
            neurons = usage.get("neurons")
            if neurons is None and header_neurons is not None:
                try:
                    neurons = float(header_neurons)
                except ValueError:
                    neurons = None
            if neurons is None:
                # Conservative fallback: count bytes as tokens so the quota guard still works.
                fallback_tokens = tokens if tokens is not None else sum(len(t.encode("utf-8")) for t in texts)
                neurons = fallback_tokens * NEURONS_PER_MILLION_TOKENS / 1_000_000
            return vectors, {"tokens": int(tokens or 0), "neurons": float(neurons)}

        delay = min(60.0, 2.0 ** (attempt + 1)) + random.random()
        if retry_after:
            try:
                delay = max(delay, min(120.0, float(retry_after)))
            except ValueError:
                pass
        print(f"{detail}; retrying in {delay:.1f}s", flush=True)
        sleep(delay)
    raise RuntimeError("Cloudflare request failed")


def connect():
    import psycopg

    dsn = os.environ.get("SUPABASE_DB_URL")
    if not dsn:
        raise SystemExit("SUPABASE_DB_URL is not set")
    return psycopg.connect(dsn, prepare_threshold=None, connect_timeout=20)


def store_batch(conn, rows: list[tuple], vectors: list[list[float]]) -> int:
    ids = [r[0] for r in rows]
    hashes = [r[1] for r in rows]
    literals = ["[" + ",".join(format(float(x), ".7g") for x in v) + "]" for v in vectors]
    with conn.transaction():
        cur = conn.execute(
            """
            UPDATE bingo.movie_chunks AS c
            SET embedding = v.embedding::extensions.halfvec,
                embedding_model = %s,
                embedded_hash = c.content_hash,
                updated_at = now()
            FROM unnest(%s::text[], %s::text[], %s::text[]) AS v(chunk_id, content_hash, embedding)
            WHERE c.chunk_id = v.chunk_id
              AND c.content_hash = v.content_hash
              AND (c.embedding IS NULL OR c.embedded_hash IS DISTINCT FROM c.content_hash)
            """,
            (MODEL, ids, hashes, literals),
        )
        written = cur.rowcount
        if written:
            # Vectors changed, so drop cached results in the same commit as this batch.
            conn.execute("DELETE FROM bingo.cache WHERE kind = 'search'")
        return written


def counts(conn) -> dict:
    total, done = conn.execute(
        f"SELECT count(*), count(*) FILTER (WHERE NOT {MISSING}) FROM bingo.movie_chunks"
    ).fetchone()
    return {"total": total, "embedded": done, "missing": total - done}


def save_metadata(conn, run: dict, changed: bool) -> dict:
    with conn.transaction():
        old = conn.execute("SELECT content FROM bingo.artifacts WHERE name = %s", (METADATA,)).fetchone()
        previous = json.loads(bytes(old[0])) if old else {}
        groups = conn.execute(
            """
            SELECT corpus_version, embedding_model, extensions.vector_dims(embedding), count(*)
            FROM bingo.movie_chunks
            WHERE embedding IS NOT NULL
            GROUP BY 1, 2, 3
            ORDER BY 1, 2, 3
            """
        ).fetchall()
        versions = sorted({g[0] for g in groups})
        usage = previous.get("usage", {})
        meta = {
            "model": MODEL,
            "dimensions": DIM,
            "corpus_versions": versions,
            "embedded_groups": [
                {"corpus_version": g[0], "model": g[1], "dimensions": g[2], "chunks": g[3]} for g in groups
            ],
            "counts": counts(conn),
            "usage": {
                "requests": int(usage.get("requests", 0)) + run["requests"],
                "input_tokens": int(usage.get("input_tokens", 0)) + run["input_tokens"],
                "neurons": round(float(usage.get("neurons", 0)) + run["neurons"], 6),
            },
            "last_run_status": run["status"],
            "updated_at": datetime.now(UTC).isoformat(),
        }
        content = json.dumps(meta, sort_keys=True).encode()
        conn.execute(
            """
            INSERT INTO bingo.artifacts (name, content, sha256, size_bytes, corpus_version, updated_at)
            VALUES (%s, %s, %s, %s, %s, now())
            ON CONFLICT (name) DO UPDATE SET content = EXCLUDED.content, sha256 = EXCLUDED.sha256,
                size_bytes = EXCLUDED.size_bytes, corpus_version = EXCLUDED.corpus_version, updated_at = now()
            """,
            (METADATA, content, hashlib.sha256(content).hexdigest(), len(content),
             versions[0] if len(versions) == 1 else None),
        )
        if changed or run["status"] == "completed" or previous.get("cache_invalidated") is False:
            # Also clear the cache if an earlier run wrote vectors but stopped before this step.
            conn.execute("DELETE FROM bingo.cache WHERE kind = 'search'")
        meta["cache_invalidated"] = True
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=3, help="Concurrent Cloudflare requests")
    ap.add_argument("--limit", type=int, default=0, help="Stop after this many chunks (0 means all)")
    ap.add_argument("--max-neurons", type=float, default=9000,
                    help="Stop this run before its reported neuron use goes beyond this limit")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if not 1 <= args.workers <= 8:
        ap.error("--workers must be between 1 and 8")
    for name in ("SUPABASE_DB_URL", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"):
        if not os.environ.get(name):
            raise SystemExit(f"{name} is not set")

    run = {"requests": 0, "input_tokens": 0, "neurons": 0.0, "written": 0, "status": "completed"}
    code = 0
    started = time.monotonic()
    conn = connect()
    conn.autocommit = True
    try:
        rows = conn.execute(
            f"SELECT chunk_id, content_hash, text FROM bingo.movie_chunks WHERE {MISSING} ORDER BY chunk_id"
        ).fetchall()
        if args.limit:
            rows = rows[: args.limit]
        # Cloudflare pads each batch to its longest text and bills for the padding.
        # Grouping texts of similar length reduces neuron use.
        rows.sort(key=lambda r: (sum(1 if ord(ch) < 128 else 3 for ch in r[2]), r[0]))
        print(f"{len(rows)} chunks to embed with {MODEL} ({DIM} dimensions)", flush=True)

        pending = deque(rows[i : i + args.batch_size] for i in range(0, len(rows), args.batch_size))
        active = {}
        failure = None
        processed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            try:
                while pending or active:
                    while pending and len(active) < args.workers and failure is None:
                        batch = pending[0]
                        inflight = sum(len(b) for b in active.values())
                        expected = (
                            run["neurons"] / processed * (inflight + len(batch))
                            if processed and run["requests"]
                            else 1.0 * (inflight + len(batch))
                        )
                        if run["neurons"] + expected > args.max_neurons:
                            if active:
                                break
                            failure = QuotaExceeded(
                                f"Local limit of {args.max_neurons:g} neurons for this run would be exceeded"
                            )
                            break
                        pending.popleft()
                        active[pool.submit(request_embeddings, [r[2] for r in batch])] = batch
                    if not active:
                        break
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in done:
                        batch = active.pop(future)
                        try:
                            vectors, usage = future.result()
                        except RequestTooLarge as e:
                            if len(batch) == 1:
                                failure = failure or e
                            else:
                                mid = len(batch) // 2
                                pending.appendleft(batch[mid:])
                                pending.appendleft(batch[:mid])
                            continue
                        except Exception as e:  # noqa: BLE001
                            if failure is None or isinstance(e, QuotaExceeded):
                                failure = e
                            continue
                        run["requests"] += 1
                        run["input_tokens"] += usage["tokens"]
                        run["neurons"] += usage["neurons"]
                        processed += len(batch)
                        try:
                            written = store_batch(conn, batch, vectors)
                        except Exception as e:
                            import psycopg

                            if not isinstance(e, psycopg.OperationalError):
                                raise
                            print(safe(f"Database connection error ({type(e).__name__}); reconnecting"), flush=True)
                            try:
                                conn.close()
                            finally:
                                conn = connect()
                                conn.autocommit = True
                            written = store_batch(conn, batch, vectors)
                        run["written"] += written
                        if run["requests"] % 10 == 0 or (not pending and not active):
                            print(
                                f"processed {processed}/{len(rows)}, written {run['written']}, "
                                f"tokens {run['input_tokens']}, neurons {run['neurons']:.1f}, "
                                f"elapsed {time.monotonic() - started:.0f}s",
                                flush=True,
                            )
                if failure is not None:
                    raise failure
            except QuotaExceeded as e:
                run["status"] = "stopped_quota"
                code = 2
                print(f"Stopped: {safe(e)}. Completed batches are saved. The free quota resets at 00:00 UTC; "
                      "rerun to resume.", flush=True)
            except KeyboardInterrupt:
                run["status"] = "interrupted"
                code = 130
            except Exception as e:  # noqa: BLE001
                run["status"] = "error"
                code = 1
                print(f"Stopped: {safe(type(e).__name__ + ': ' + str(e))}", file=sys.stderr, flush=True)

        if run["requests"] or args.limit == 0:
            meta = save_metadata(conn, run, changed=bool(run["written"]))
            print(json.dumps({"run": run, "metadata": meta}, indent=1), flush=True)
        else:
            print(json.dumps({"run": run, "counts": counts(conn)}, indent=1), flush=True)
    finally:
        conn.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
