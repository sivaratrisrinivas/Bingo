# Milestone 1, phase B

## Catalog

The full catalog is built with:

```
python ingest/ingest.py all --out /workspace/bingo-data/full
```

The reserved Indian slots are split into language buckets, so the Indian part of the catalog is not mostly Hindi. Of 1,000 reserved slots: Hindi 220, Telugu 180, Tamil 180, Malayalam 160, Kannada 140, other Indian languages 120. Inside a bucket, films are taken by sitelink count. A film that lists several languages goes to the bucket of the first Indian language listed on Wikidata.

## Database

Bingo uses schema `bingo` in a shared Supabase project. The initial migration is `supabase/migrations/0001_bingo_schema.sql`. It creates all tables, indexes and functions in `bingo`, and uses `extensions.halfvec` for vectors. It does not create the schema, because the app role cannot create schemas, and it does not touch other schemas.

Row level security is enabled and forced on every table. The only policy on each table is for the server role that runs the migration. The `anon` and `authenticated` roles have no access to the schema.

`bingo.match_movies(query_embedding, match_count)` does exact vector search and returns the best chunk per film, closest first.

The compressed BM25 index is stored in `bingo.artifacts` as bytea, not in Supabase Storage.

Load the catalog with:

```
python scripts/load_catalog.py --data /workspace/bingo-data/full --migrate
```

The loader reads `SUPABASE_DB_URL`. It connects with `prepare_threshold=None`, which suits the transaction pooler.

## Search API

- `POST /api/search` with JSON `{query, visitor_id, opt_out, ref}`.
- Send `Accept: application/x-ndjson` to `/api/search` to receive the search results as the first line and the explanation as the second line. Without that header, the response is one JSON object containing both.
- `POST /api/feedback` with JSON `{search_id, kind, movie_id, picked_title}`. Kinds: `this_is_the_one`, `none_of_these`, `picked_movie`.

Search checks rate limits (10 per minute and 50 per day per visitor and per daily salted IP hash, plus a global daily cap of 1,000 searches), reads the exact cache, runs BM25 and vector search, and fuses them with RRF. If the embedding call or vector search fails, it returns BM25 results and does not cache them. It writes one row to `bingo.searches`, with emails, phone numbers and key-like strings redacted, and sends a Langfuse trace in the background.

## Web app

The Next.js app is in `app/`. It calls `/api/search` and `/api/feedback` on the same origin. For local development, run `python api/dev_server.py` and start Next.js with `BINGO_PYTHON_ORIGIN=http://127.0.0.1:8787`.

Nothing has been deployed.

## Vercel routing

Vercel maps `api/search.py` to `/api/search` for projects that are not a Python framework. For a Python backend next to another framework, the current docs say to use Services:

- https://vercel.com/docs/functions/runtimes/python/api-directory
- https://vercel.com/docs/functions/runtimes/python
- https://vercel.com/docs/services
- https://vercel.com/docs/services/routing

`vercel.json` defines two services in this project. `frontend` is Next.js. `backend` is Python, with entrypoint `api/wsgi.py`. Top-level rewrites send `/api/search` and `/api/feedback` to the backend and everything else to Next.js. A rewrite keeps the original path, so the WSGI app still sees `/api/search` and `/api/feedback`.

Vercel reads `api/requirements.txt` next to the entrypoint, so the function gets nltk and psycopg and not the torch stack in the root `pyproject.toml`. The backend root is the repo root, so the function can import `cli/lib`.

Services are in beta. This routing has not been checked on a deployment, because this branch is not deployed.

## Catalog load

`scripts/load_catalog.py` upserts movies and chunks and replaces the BM25 artifact. A chunk keeps its stored vector when the content hash is unchanged and the input has no new vector. If the content hash changed and there is no new vector, the stored vector is cleared so a later run can fill it. Chunks and movies that are no longer in the input are deleted. Running the loader again with the same files does not duplicate rows.

Later loads read the existing catalog and skip unchanged rows. Once embeddings are available, run the ingest embed stage and then the loader again. For unchanged chunks, it writes vectors only where the vector is missing, belongs to different content, or uses a different model. When the catalog or its vectors change, the loader clears the search cache.

## Embeddings

Fill missing vectors directly in the database with:

```
python scripts/embed_missing.py
```

The script reads `SUPABASE_DB_URL`, `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` from the environment. It commits each batch and skips chunks that already have a vector for their current content, so it can be rerun after an interruption. It retries rate-limit and temporary server errors with backoff, splits batches that are too large, and stops on a daily quota error. The free quota resets at 00:00 UTC (05:30 IST).

Each chunk records `embedding_model`, `embedded_hash` and `corpus_version` in `bingo.movie_chunks`. The `embedding` column is `extensions.halfvec(1024)`. The `embeddings_metadata.json` row in `bingo.artifacts` records the model, dimensions, corpus version and usage totals.

On 2 January 2027, all 9,748 chunks were embedded with `@cf/baai/bge-m3` (1,024 dimensions, corpus version `full`). Cloudflare reported 5,984,866 input tokens and 6,431.26 neurons for the catalog batches. The reported token count includes padding, because each batch is padded to its longest text. The script now groups texts of similar length to reduce that padding.

Vector search is exact. After the load, `ANALYZE` was run on `bingo.movie_chunks`, and an exact search over all 9,748 chunks took about 100 ms inside the database, so there is no HNSW index yet.

## Search latency

Apply `supabase/migrations/0002_bingo_search_roundtrips.sql` before running this version of the search API. It is also applied by `scripts/load_catalog.py --migrate`.

An uncached hybrid search makes two database calls before responding:

1. `bingo.begin_search` checks the rate limits, reads the catalog version and looks up the cache.
2. `bingo.search_with_details` runs the vector search and returns movie details for both the vector and BM25 candidates.

A cache hit needs only the first call. A cold instance loads the BM25 index once and keeps it in memory. The index is transferred in binary form. For an uncached search, the query embedding is requested in parallel with loading and searching the BM25 index.

After the result is ready, `bingo.finish_search` writes the cache and the search log in one background call. The HTTP response does not wait for this write. The server finishes the write after sending the response, before ending the invocation. Feedback waits for a pending log if it has not been written yet.

Database connections are pooled within each process, because the HTTP server can handle different requests on different threads.

`vercel.json` sets the function region to Mumbai (`bom1`), near the Supabase database in ap-south-1.

### Local measurements

Measured on 2 January 2027 (IST) through the local HTTP server against the live database, with the result cache cleared before each measurement. Each cold measurement started a new process. Process startup itself is not included in the request time.

| Query | Previous cold or warm | New cold | New warm |
| --- | --- | --- | --- |
| 1 | 8,521.5 ms (cold) | 5,118.9 ms | 989.6 ms |
| 2 | 4,611.0 ms (warm) | 11,509.7 ms | 1,078.5 ms |
| 3 | 4,264.1 ms (warm) | 9,245.5 ms | 1,459.2 ms |
| 4 | 4,366.6 ms (warm) | 5,376.8 ms | 1,110.6 ms (retry) |
| 5 | 4,241.9 ms (warm) | 5,202.9 ms | 1,328.2 ms |

The first warm run of query 4 took 6,516.9 ms and fell back to BM25 because the Cloudflare embedding request timed out. The retry returned hybrid results. Some cold runs were slower than before because downloading the index and running the vector query varied between requests.

## Review fixes

Migrations `supabase/migrations/0003_bingo_review_fixes.sql` and `supabase/migrations/0004_bingo_review_fixes_2.sql` change the search functions. Apply them before running this version.

- Search checks the IP limits before it creates visitor counters.
- A catalog revision changes whenever films, chunks, vectors or artifacts change. The revision is part of the cache key, and a finished search stores its result only if the revision is unchanged.
- Feedback is limited to 20 per minute and 200 per day per IP, and to 5 rows per search.
- Search logs and feedback older than 30 days, and counters older than 2 days, are deleted by the background write of a search, at most once an hour.
- IPv6 clients are grouped by their /64 prefix before the IP is hashed.
- Traces are sent to Langfuse as OTLP spans at `/api/public/otel/v1/traces`.

## Limits and storage

- Bingo allows 1,000 searches per day in total. Set `BINGO_GLOBAL_DAILY_SEARCHES` to change this limit.
- Search logs and feedback are kept for 30 days.
- If the database is larger than 400 MB (419,430,400 bytes), Bingo stops saving search logs and feedback. Search itself still works. Set `BINGO_DB_WRITE_LIMIT_BYTES` to change the threshold. Each instance checks the database size at most once a minute.
- Langfuse traces are sent on a separate background thread pool from database writes.
- Feedback writes carry a unique request id, so retrying after a lost database connection does not save the same feedback twice.

## Open item for M4

RRF scores are rounded to three decimals in `cli/lib/rrf.py`, which can create ties. Ranking has not been changed, because the evaluation baselines were measured with the current behavior.
