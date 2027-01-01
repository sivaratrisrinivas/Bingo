# Bingo

Find the movie you half remember. Describe a scene, a character, or a vague memory in plain language and get up to five matching films from a 5,000-film catalog (4,000 global films and 1,000 Indian films across Hindi, Telugu, Tamil, Malayalam, Kannada, and other languages).

## How search works

1. **Keyword search (BM25)**: Searches a gzipped BM25 index stored in Supabase (`bingo.artifacts`) with Porter stemming and hyphen-aware tokenization.
2. **Semantic search**: Embeds the user's query with Cloudflare Workers AI (`@cf/baai/bge-m3`) and runs exact cosine search over 9,748 plot chunks in Supabase pgvector (`bingo.movie_chunks`).
3. **Weighted RRF**: Combines BM25 and semantic candidate lists with weighted Reciprocal Rank Fusion (`k = 60`, semantic weight `0.1`).
4. **Short explanation**: After the movie cards appear, the browser requests `POST /api/explain` to write a one- or two-sentence explanation of the top match.

## Fallback chain and privacy

Bingo runs on free tiers and fails over cleanly without showing errors to visitors:

- **Explanations**: Tries Groq (`openai/gpt-oss-20b`, free tier, 6 second timeout, global cap of 90 explanations per day, 10 per visitor and per IP per day, short circuit breaker after 3 consecutive failures or any Groq 429). If Groq fails, hits its cap, or its circuit is open, Bingo returns plain search results with a neutral note. Anthropic (`claude-haiku-5-5`) is off by default and only runs if `BINGO_ANTHROPIC_FALLBACK=1` and `ANTHROPIC_API_KEY` are both set.
- **Privacy opt-out**: Visitors who tick "Do not save the text of my searches" have their query text omitted from Postgres logs and Langfuse traces, and Bingo skips the Groq call completely.
- **Embeddings down**: If Cloudflare Workers AI fails or hits its daily free quota, search falls back to BM25 keyword results and logs one warning with the error class and HTTP status.
- **Langfuse down**: Tracing runs in the background over OTLP (`/api/public/otel/v1/traces`). Missing keys log one startup warning; export errors never block search.
- **Database write guard**: If Postgres exceeds `BINGO_DB_WRITE_LIMIT_BYTES` (default 400 MB), search continues working while skipping log and feedback writes.

## Search evaluation

All numbers come from the frozen 130-case held-out test set (`eval/m2/test.jsonl`, 120 answerable cases and 10 unsupported cases, split by movie so no film appears in both dev and test). The full breakdown lives at `/results`.

### Held-out test set (120 answerable cases)

| System | Recall@5 | Recall@20 | Recall@50 | MRR@10 | Comparison slice |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.8500 (102/120) | 0.8917 (107/120) | 0.9500 (114/120) | 0.7944 | 8/13 |
| Semantic search | 0.4917 (59/120) | 0.7083 (85/120) | 0.7667 (92/120) | 0.3918 | 4/13 |
| Equal RRF | 0.7917 (95/120) | 0.9167 (110/120) | 0.9417 (113/120) | 0.6908 | 6/13 |
| Weighted RRF | 0.8583 (103/120) | 0.9083 (109/120) | 0.9500 (114/120) | 0.7883 | 8/13 |

Weighted RRF beats equal RRF by +0.0667 on Recall@5 (paired bootstrap 95% CI: +0.0167 to +0.1250) and +0.0975 on MRR@10 (95% CI: +0.0525 to +0.1459). Compared to plain BM25, Weighted RRF is effectively tied (+0.0083 Recall@5, 95% CI 0.0000 to +0.0250; -0.0061 MRR@10, 95% CI -0.0459 to +0.0328).

### Dev set (120 answerable cases)

| System | Recall@5 | Recall@20 | Recall@50 | MRR@10 | Comparison slice |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.8417 (101/120) | 0.9083 (109/120) | 0.9500 (114/120) | 0.7521 | 7/13 |
| Semantic search | 0.6083 (73/120) | 0.7750 (93/120) | 0.8583 (103/120) | 0.4946 | 7/13 |
| Equal RRF | 0.8417 (101/120) | 0.9417 (113/120) | 0.9583 (115/120) | 0.7355 | 8/13 |
| Weighted RRF (current default) | 0.8833 (106/120) | 0.9083 (109/120) | 0.9500 (114/120) | 0.7723 | 7/13 |

## Restore from scratch

### 1. Prerequisites

- Python 3.13 with `uv`
- Node.js 22 with `npm`
- A Supabase Postgres database with the `vector` extension enabled in schema `extensions`
- A Cloudflare Workers AI account and API token
- A Groq API key (free tier)
- Optional: Langfuse Cloud project keys for tracing

### 2. Environment variables

Set these names in Vercel (Production and Preview) or your local shell. Never commit values to git.

- `SUPABASE_DB_URL`: Postgres connection string for the `bingo_app` role (restricted to schema `bingo`)
- `IP_HASH_SALT`: random secret string used to hash client IPs daily for rate limiting
- `CLOUDFLARE_ACCOUNT_ID`: Cloudflare account ID for Workers AI
- `CLOUDFLARE_API_TOKEN`: Cloudflare Workers AI token
- `GROQ_API_KEY`: Groq API key for explanations
- `LANGFUSE_PUBLIC_KEY`: Langfuse public key (optional)
- `LANGFUSE_SECRET_KEY`: Langfuse secret key (optional)
- `LANGFUSE_BASE_URL`: Langfuse host, default `https://cloud.langfuse.com` (optional)
- `LANGFUSE_PROJECT_ID`: Langfuse project id for the `langfuse-project-id` header (optional). If unset, Bingo looks up the project named bingo once per instance.
- `BINGO_ANTHROPIC_FALLBACK`: set to `1` only if you want paid Anthropic fallback (default off)
- `ANTHROPIC_API_KEY`: required only when `BINGO_ANTHROPIC_FALLBACK=1`
- `BINGO_DAILY_EXPLANATIONS`: daily global cap on LLM explanations (default `90`, kept under the Groq free tier of 100 requests per day)
- `BINGO_GLOBAL_DAILY_SEARCHES`: daily global cap on searches (default `1000`)
- `BINGO_DB_WRITE_LIMIT_BYTES`: pause log and feedback writes above this database size (default `419430400`, 400 MB)
- `BINGO_FUSION`: `weighted_rrf` (default) or `equal_rrf`
- `BINGO_SEMANTIC_WEIGHT`: semantic weight for weighted RRF (default `0.1`)
- `NEXT_PUBLIC_SITE_URL`: canonical public URL for Open Graph metadata (optional)

### 3. Database schema

Apply migrations in order inside your Supabase database:

```bash
for f in supabase/migrations/0001_bingo_schema.sql \
         supabase/migrations/0002_bingo_search_roundtrips.sql \
         supabase/migrations/0003_bingo_review_fixes.sql \
         supabase/migrations/0004_bingo_review_fixes_2.sql \
         supabase/migrations/0005_bingo_explanations.sql \
         supabase/migrations/0006_bingo_explanation_claims.sql; do
  psql "$SUPABASE_DB_URL" -v ON_ERROR_STOP=1 -f "$f"
done
```

### 4. Catalog ingest and hosted embeddings

```bash
uv sync --frozen

# Select 5,000 films from Wikidata
uv run python ingest/ingest.py select --out ./bingo-data

# Fetch Wikidata details and Wikipedia introductions and plots
uv run python ingest/ingest.py fetch --out ./bingo-data

# Split the films into searchable chunks
uv run python ingest/ingest.py chunk --out ./bingo-data

# Load movies, chunks, and the gzipped BM25 artifact into schema bingo
uv run python scripts/load_catalog.py --data ./bingo-data

# Embed missing chunks with Cloudflare Workers AI (@cf/baai/bge-m3)
uv run python scripts/embed_missing.py --max-neurons 5000
```

Run the ingest stages in order, using the same `--out` directory. Each stage is resumable if it is interrupted.

Embedding the whole catalog takes more than one day. Cloudflare gives 10,000 free neurons a day, and all offline jobs together (catalog embeddings, evals, labeling and experiments) may use at most 7,000 of them. Keep the remaining 3,000 for live search. `--max-neurons 5000` is the recommended limit per day, and it applies to a single run. The script does not remember usage from earlier runs, so add up every offline run for the same UTC day and lower the limit if you run it again that day. Do not run offline jobs in parallel if their combined limits exceed that budget.

Each embedded batch is saved as it finishes. If the script reaches its limit, it stops with exit code 2. Rerun the same command after the quota resets at 00:00 UTC (05:30 IST), and repeat on later days until it reports `0 chunks to embed`. It resumes with the chunks that still need embeddings.

### 5. Local development and deploy

```bash
# Terminal 1: Python API on http://127.0.0.1:8787
uv run python api/dev_server.py

# Terminal 2: Next.js frontend
npm ci
BINGO_PYTHON_ORIGIN=http://127.0.0.1:8787 npm run dev
```

Deploy to Vercel with `vercel.json` (Vercel Services routes `/api/search`, `/api/explain`, and `/api/feedback` to `api/wsgi.py` and everything else to Next.js).

### 6. Running tests and evals

```bash
# Unit tests and mocked kill tests
uv run pytest -q

# PR dev retrieval eval gate (130 dev cases, cached embeddings, zero Cloudflare calls)
uv run python eval/ci/run_dev_gate.py --source traces

# Live read-only DB dev eval gate (requires SUPABASE_DB_URL)
uv run python eval/ci/run_dev_gate.py --source db

# Full M2 baseline script (dev split)
uv run python eval/m2/run_baseline.py --split dev --modes bm25
```

See `docs/ci-gate.md` for the pull request gate and production promote gate setup.

## Data attribution and licenses

Film metadata comes from [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing) (CC0). Plot summaries and introductions come from [Wikipedia](https://en.wikipedia.org/wiki/Wikipedia:Reusing_Wikipedia_content) and are used under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Every movie card links back to its Wikipedia article.
