#!/usr/bin/env python3
"""Load ingest output, embeddings and the BM25 index into the bingo schema.

Reads SUPABASE_DB_URL from the environment. Never prints it.
Applies supabase/migrations/*.sql first when --migrate is given.

  python scripts/load_catalog.py --data /workspace/bingo-data/full --migrate
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))

from build_index import build as build_bm25


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def connect():
    import psycopg

    dsn = os.environ.get("SUPABASE_DB_URL")
    if not dsn:
        raise SystemExit("SUPABASE_DB_URL is not set")
    return psycopg.connect(dsn, prepare_threshold=None, connect_timeout=20)


def migrate(conn) -> None:
    for path in sorted((ROOT / "supabase" / "migrations").glob("*.sql")):
        conn.execute(path.read_text())
        print(f"applied {path.name}")
    conn.commit()


def halfvec_literal(vector: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def load(conn, data: Path, corpus_version: str) -> dict:
    films = read_jsonl(data / "films.jsonl")
    chunks = read_jsonl(data / "chunks.jsonl")
    state_path = data / "embeddings_state.json"
    embeddings = {}
    model = None
    if state_path.exists():
        state = json.loads(state_path.read_text())
        model = state.get("model")
        embeddings = state.get("chunks", {})

    with conn.cursor() as cur:
        for f in films:
            cur.execute(
                """
                INSERT INTO bingo.movies (
                    qid, title, alt_titles, year, languages, countries, directors, "cast", intro,
                    intro_first_paragraph, plot, wikipedia_title, wikipedia_url, wikipedia_revid,
                    wikidata_revid, sitelinks, indian, indian_bucket, selection_source, corpus_version, updated_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, now())
                ON CONFLICT (qid) DO UPDATE SET
                    title = EXCLUDED.title, alt_titles = EXCLUDED.alt_titles, year = EXCLUDED.year,
                    languages = EXCLUDED.languages, countries = EXCLUDED.countries, directors = EXCLUDED.directors,
                    "cast" = EXCLUDED."cast", intro = EXCLUDED.intro,
                    intro_first_paragraph = EXCLUDED.intro_first_paragraph, plot = EXCLUDED.plot,
                    wikipedia_title = EXCLUDED.wikipedia_title, wikipedia_url = EXCLUDED.wikipedia_url,
                    wikipedia_revid = EXCLUDED.wikipedia_revid, wikidata_revid = EXCLUDED.wikidata_revid,
                    sitelinks = EXCLUDED.sitelinks, indian = EXCLUDED.indian, indian_bucket = EXCLUDED.indian_bucket,
                    selection_source = EXCLUDED.selection_source, corpus_version = EXCLUDED.corpus_version,
                    updated_at = now()
                """,
                (
                    f["qid"], f["title"], f.get("alt_titles") or [], f.get("year"), f.get("languages") or [],
                    f.get("countries") or [], f.get("directors") or [], f.get("cast") or [], f["intro"],
                    f.get("intro_first_paragraph"), f["plot"], f["wikipedia_title"], f["wikipedia_url"],
                    f.get("wikipedia_revid"), f.get("wikidata_revid"), f.get("sitelinks"), bool(f.get("indian")),
                    f.get("indian_bucket"), f.get("selection_source"), corpus_version,
                ),
            )
        embedded = 0
        for c in chunks:
            emb = embeddings.get(c["chunk_id"])
            vector = None
            embedded_hash = None
            if emb and emb.get("content_hash") == c["content_hash"] and emb.get("vector"):
                vector = halfvec_literal(emb["vector"])
                embedded_hash = emb["content_hash"]
                embedded += 1
            cur.execute(
                """
                INSERT INTO bingo.movie_chunks (
                    chunk_id, qid, chunk_index, text, words, content_hash, embedding, embedding_model,
                    embedded_hash, wikipedia_revid, corpus_version, updated_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s::extensions.halfvec,%s,%s,%s,%s, now())
                ON CONFLICT (chunk_id) DO UPDATE SET
                    text = EXCLUDED.text, words = EXCLUDED.words, content_hash = EXCLUDED.content_hash,
                    embedding = CASE
                        WHEN EXCLUDED.embedding IS NOT NULL THEN EXCLUDED.embedding
                        WHEN bingo.movie_chunks.content_hash = EXCLUDED.content_hash THEN bingo.movie_chunks.embedding
                        ELSE NULL END,
                    embedding_model = COALESCE(EXCLUDED.embedding_model, bingo.movie_chunks.embedding_model),
                    embedded_hash = CASE
                        WHEN EXCLUDED.embedded_hash IS NOT NULL THEN EXCLUDED.embedded_hash
                        WHEN bingo.movie_chunks.content_hash = EXCLUDED.content_hash THEN bingo.movie_chunks.embedded_hash
                        ELSE NULL END,
                    wikipedia_revid = EXCLUDED.wikipedia_revid, corpus_version = EXCLUDED.corpus_version,
                    updated_at = now()
                """,
                (
                    c["chunk_id"], c["qid"], c["chunk_index"], c["text"], c.get("words"), c["content_hash"],
                    vector, model if vector else None, embedded_hash, c.get("wikipedia_revid"), corpus_version,
                ),
            )
        qids = [f["qid"] for f in films]
        if qids:
            cur.execute("DELETE FROM bingo.movies WHERE qid <> ALL(%s)", (qids,))

        index_path = data / "bm25_index.json.gz"
        build_bm25(data / "documents.jsonl", index_path)
        content = index_path.read_bytes()
        cur.execute(
            """
            INSERT INTO bingo.artifacts (name, content, sha256, size_bytes, corpus_version, updated_at)
            VALUES ('bm25_index.json.gz', %s, %s, %s, %s, now())
            ON CONFLICT (name) DO UPDATE SET content = EXCLUDED.content, sha256 = EXCLUDED.sha256,
                size_bytes = EXCLUDED.size_bytes, corpus_version = EXCLUDED.corpus_version, updated_at = now()
            """,
            (content, hashlib.sha256(content).hexdigest(), len(content), corpus_version),
        )
    conn.commit()
    return {
        "films": len(films),
        "chunks": len(chunks),
        "chunks_with_embeddings": embedded,
        "bm25_bytes": len(content),
        "corpus_version": corpus_version,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--corpus-version", default=None)
    ap.add_argument("--migrate", action="store_true")
    args = ap.parse_args()
    data = Path(args.data)
    version = args.corpus_version or data.name
    with connect() as conn:
        if args.migrate:
            migrate(conn)
        print(json.dumps(load(conn, data, version), indent=1))


if __name__ == "__main__":
    main()
