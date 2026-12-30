-- Bingo catalog, logs, cache and counters.
-- Everything lives in schema bingo so it can share a database with other apps.
-- The vector extension is expected in schema extensions. Nothing outside bingo is changed.
-- The bingo schema must already exist; the app role cannot create schemas.
-- Safe to run again: every statement uses IF NOT EXISTS or CREATE OR REPLACE.


CREATE TABLE IF NOT EXISTS bingo.movies (
    qid text PRIMARY KEY,
    title text NOT NULL,
    alt_titles text[] NOT NULL DEFAULT '{}',
    year integer,
    languages text[] NOT NULL DEFAULT '{}',
    countries text[] NOT NULL DEFAULT '{}',
    directors text[] NOT NULL DEFAULT '{}',
    "cast" text[] NOT NULL DEFAULT '{}',
    intro text NOT NULL,
    intro_first_paragraph text,
    plot text NOT NULL,
    wikipedia_title text NOT NULL,
    wikipedia_url text NOT NULL,
    wikipedia_revid bigint,
    wikidata_revid bigint,
    sitelinks integer,
    indian boolean NOT NULL DEFAULT false,
    indian_bucket text,
    selection_source text,
    corpus_version text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS bingo.movie_chunks (
    chunk_id text PRIMARY KEY,
    qid text NOT NULL REFERENCES bingo.movies (qid) ON DELETE CASCADE,
    chunk_index smallint NOT NULL CHECK (chunk_index IN (1, 2)),
    text text NOT NULL,
    words integer,
    content_hash text NOT NULL,
    embedding extensions.halfvec(1024),
    embedding_model text,
    embedded_hash text,
    wikipedia_revid bigint,
    corpus_version text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (qid, chunk_index)
);

CREATE INDEX IF NOT EXISTS movie_chunks_qid_idx ON bingo.movie_chunks (qid);

CREATE TABLE IF NOT EXISTS bingo.searches (
    id uuid PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now(),
    visitor_id text,
    ip_hash text,
    referral text,
    query_text text,
    text_logging_opt_out boolean NOT NULL DEFAULT false,
    corpus_version text,
    pipeline_version text,
    mode text,
    bm25_ids text[] NOT NULL DEFAULT '{}',
    vector_ids text[] NOT NULL DEFAULT '{}',
    result_ids text[] NOT NULL DEFAULT '{}',
    cache_hit boolean NOT NULL DEFAULT false,
    fallback text,
    error text,
    embedding_model text,
    latency_ms integer,
    embedding_ms integer,
    retrieval_ms integer,
    result_count integer
);

CREATE INDEX IF NOT EXISTS searches_created_at_idx ON bingo.searches (created_at);

CREATE TABLE IF NOT EXISTS bingo.feedback (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    search_id uuid NOT NULL REFERENCES bingo.searches (id) ON DELETE CASCADE,
    kind text NOT NULL CHECK (kind IN ('this_is_the_one', 'none_of_these', 'picked_movie')),
    movie_qid text,
    picked_title text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS feedback_search_id_idx ON bingo.feedback (search_id);

CREATE TABLE IF NOT EXISTS bingo.cache (
    key text PRIMARY KEY,
    kind text NOT NULL,
    value jsonb NOT NULL,
    size_bytes integer NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    last_hit_at timestamptz,
    expires_at timestamptz NOT NULL
);

CREATE INDEX IF NOT EXISTS cache_expires_at_idx ON bingo.cache (expires_at);
CREATE INDEX IF NOT EXISTS cache_created_at_idx ON bingo.cache (created_at);

CREATE TABLE IF NOT EXISTS bingo.usage_counters (
    scope text NOT NULL,
    subject text NOT NULL,
    window_start timestamptz NOT NULL,
    count integer NOT NULL DEFAULT 0,
    amount numeric NOT NULL DEFAULT 0,
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (scope, subject, window_start)
);

CREATE TABLE IF NOT EXISTS bingo.eval_cases (
    id text PRIMARY KEY,
    query text NOT NULL,
    source text NOT NULL,
    split text,
    answerable boolean,
    expected_qids text[] NOT NULL DEFAULT '{}',
    slice text,
    notes text,
    dataset_version text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS bingo.labels (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    case_id text REFERENCES bingo.eval_cases (id) ON DELETE CASCADE,
    search_id uuid REFERENCES bingo.searches (id) ON DELETE SET NULL,
    kind text NOT NULL,
    value jsonb NOT NULL,
    labeler text,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Compressed BM25 index and other build artifacts, kept private in the bingo schema.
CREATE TABLE IF NOT EXISTS bingo.artifacts (
    name text PRIMARY KEY,
    content bytea NOT NULL,
    sha256 text NOT NULL,
    size_bytes integer NOT NULL,
    corpus_version text,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS bingo.schema_migrations (
    version text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
);

-- Server-only access: row level security on, no policies for anon or authenticated.
DO $$
DECLARE
    t text;
BEGIN
    FOREACH t IN ARRAY ARRAY[
        'movies', 'movie_chunks', 'searches', 'feedback', 'cache', 'usage_counters',
        'eval_cases', 'labels', 'artifacts', 'schema_migrations'
    ]
    LOOP
        EXECUTE format('ALTER TABLE bingo.%I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE bingo.%I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('DROP POLICY IF EXISTS bingo_server_all ON bingo.%I', t);
        EXECUTE format(
            'CREATE POLICY bingo_server_all ON bingo.%I FOR ALL TO %I USING (true) WITH CHECK (true)',
            t, current_user
        );
    END LOOP;
END
$$;

REVOKE ALL ON ALL TABLES IN SCHEMA bingo FROM PUBLIC;

-- Exact vector search: best chunk per film, closest first.
CREATE OR REPLACE FUNCTION bingo.match_movies(
    query_embedding extensions.halfvec(1024),
    match_count integer DEFAULT 50
)
RETURNS TABLE (qid text, chunk_id text, distance double precision)
LANGUAGE sql
STABLE
SET search_path = bingo, extensions
AS $$
    SELECT best.qid, best.chunk_id, best.distance
    FROM (
        SELECT DISTINCT ON (c.qid)
            c.qid,
            c.chunk_id,
            (c.embedding OPERATOR(extensions.<=>) query_embedding)::double precision AS distance
        FROM bingo.movie_chunks c
        WHERE c.embedding IS NOT NULL
        ORDER BY c.qid, c.embedding OPERATOR(extensions.<=>) query_embedding
    ) best
    ORDER BY best.distance
    LIMIT match_count
$$;

-- Atomic counter increment. Returns the new count.
CREATE OR REPLACE FUNCTION bingo.bump_counter(
    p_scope text,
    p_subject text,
    p_window_start timestamptz,
    p_by integer DEFAULT 1
)
RETURNS integer
LANGUAGE sql
SET search_path = bingo, extensions
AS $$
    INSERT INTO bingo.usage_counters (scope, subject, window_start, count)
    VALUES (p_scope, p_subject, p_window_start, p_by)
    ON CONFLICT (scope, subject, window_start)
    DO UPDATE SET count = bingo.usage_counters.count + EXCLUDED.count, updated_at = now()
    RETURNING count
$$;

INSERT INTO bingo.schema_migrations (version) VALUES ('0001_bingo_schema')
ON CONFLICT (version) DO NOTHING;
