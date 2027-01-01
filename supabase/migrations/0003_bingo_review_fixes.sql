-- Review fixes for the search path. Everything stays in schema bingo.
-- 1. Check the IP limits before creating visitor counters.
-- 2. Track a catalog revision that changes on every catalog or embedding update.
-- 3. Limit feedback and cap feedback rows per search.
-- 4. Delete search logs and feedback after 30 days, and drop old counters.

CREATE TABLE IF NOT EXISTS bingo.catalog_revision (
    id boolean PRIMARY KEY DEFAULT true CHECK (id),
    revision bigint NOT NULL DEFAULT 1,
    updated_at timestamptz NOT NULL DEFAULT now()
);

INSERT INTO bingo.catalog_revision (id, revision) VALUES (true, 1)
ON CONFLICT (id) DO NOTHING;

ALTER TABLE bingo.catalog_revision ENABLE ROW LEVEL SECURITY;
ALTER TABLE bingo.catalog_revision FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS bingo_server_all ON bingo.catalog_revision;
CREATE POLICY bingo_server_all ON bingo.catalog_revision FOR ALL TO CURRENT_USER USING (true) WITH CHECK (true);
REVOKE ALL ON bingo.catalog_revision FROM PUBLIC;

CREATE OR REPLACE FUNCTION bingo.bump_catalog_revision()
RETURNS trigger
LANGUAGE plpgsql
SET search_path = bingo, extensions
AS $$
BEGIN
    UPDATE bingo.catalog_revision SET revision = revision + 1, updated_at = now() WHERE id;
    RETURN NULL;
END;
$$;

-- Any change to films, chunks (including vectors) or the BM25 artifact bumps the revision.
DROP TRIGGER IF EXISTS bingo_movies_revision ON bingo.movies;
CREATE TRIGGER bingo_movies_revision
AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON bingo.movies
FOR EACH STATEMENT EXECUTE FUNCTION bingo.bump_catalog_revision();

DROP TRIGGER IF EXISTS bingo_chunks_revision ON bingo.movie_chunks;
CREATE TRIGGER bingo_chunks_revision
AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON bingo.movie_chunks
FOR EACH STATEMENT EXECUTE FUNCTION bingo.bump_catalog_revision();

DROP TRIGGER IF EXISTS bingo_artifacts_revision ON bingo.artifacts;
CREATE TRIGGER bingo_artifacts_revision
AFTER INSERT OR UPDATE OR DELETE ON bingo.artifacts
FOR EACH STATEMENT EXECUTE FUNCTION bingo.bump_catalog_revision();

CREATE OR REPLACE FUNCTION bingo.begin_search(
    p_query_digest text,
    p_context text,
    p_visitor text,
    p_ip_hash text,
    p_minute timestamptz,
    p_day timestamptz,
    p_per_minute integer,
    p_per_day integer,
    p_global_daily integer
)
RETURNS jsonb
LANGUAGE plpgsql
VOLATILE
SET search_path = bingo, extensions
AS $$
DECLARE
    v_corpus text;
    v_sha text;
    v_revision text;
    v_key text;
    v_cached jsonb;
BEGIN
    -- The IP is checked first, so a blocked client cannot create visitor counter rows
    -- by sending a new visitor_id with every request.
    IF bingo.bump_counter('search_minute', 'ip:' || p_ip_hash, p_minute, 1) > p_per_minute THEN
        RETURN jsonb_build_object('limit', 'minute');
    END IF;
    IF bingo.bump_counter('search_day', 'ip:' || p_ip_hash, p_day, 1) > p_per_day THEN
        RETURN jsonb_build_object('limit', 'day');
    END IF;
    IF bingo.bump_counter('search_minute', 'visitor:' || p_visitor, p_minute, 1) > p_per_minute THEN
        RETURN jsonb_build_object('limit', 'minute');
    END IF;
    IF bingo.bump_counter('search_day', 'visitor:' || p_visitor, p_day, 1) > p_per_day THEN
        RETURN jsonb_build_object('limit', 'day');
    END IF;
    IF bingo.bump_counter('search_day', 'global', p_day, 1) > p_global_daily THEN
        RETURN jsonb_build_object('limit', 'global');
    END IF;

    SELECT a.corpus_version, a.sha256 INTO v_corpus, v_sha
    FROM bingo.artifacts a
    WHERE a.name = 'bm25_index.json.gz';
    v_corpus := coalesce(nullif(v_corpus, ''), 'unknown');

    SELECT r.revision::text INTO v_revision FROM bingo.catalog_revision r WHERE r.id;
    v_revision := coalesce(v_revision, '0');

    v_key := encode(sha256(convert_to(
        p_query_digest || ':' || octet_length(v_corpus)::text || ':' || v_corpus || ':' || p_context
        || ':' || v_revision,
        'UTF8')), 'hex');

    BEGIN
        UPDATE bingo.cache c SET last_hit_at = now()
        WHERE c.key = v_key AND c.expires_at > now()
        RETURNING c.value INTO v_cached;
    EXCEPTION WHEN OTHERS THEN
        v_cached := NULL;
    END;

    RETURN jsonb_build_object(
        'corpus_version', v_corpus,
        'index_sha', v_sha,
        'catalog_revision', v_revision,
        'cache_key', v_key,
        'cached', v_cached
    );
END;
$$;

-- The old signature checked only the BM25 hash. Drop it so callers use the revision check.
DROP FUNCTION IF EXISTS bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text);

CREATE OR REPLACE FUNCTION bingo.finish_search(
    p_log jsonb,
    p_cache_key text,
    p_cache_value jsonb,
    p_cache_size integer,
    p_ttl_seconds integer,
    p_max_bytes bigint,
    p_index_sha text,
    p_catalog_revision text
)
RETURNS void
LANGUAGE plpgsql
VOLATILE
SET search_path = bingo, extensions
AS $$
BEGIN
    IF p_cache_key IS NOT NULL THEN
        BEGIN
            -- Do not cache a result if the catalog or its vectors changed while the search was running.
            IF EXISTS (
                SELECT 1 FROM bingo.artifacts a
                WHERE a.name = 'bm25_index.json.gz' AND a.sha256 = p_index_sha
            ) AND EXISTS (
                SELECT 1 FROM bingo.catalog_revision r
                WHERE r.id AND r.revision::text = p_catalog_revision
            ) THEN
                INSERT INTO bingo.cache (key, kind, value, size_bytes, expires_at)
                VALUES (p_cache_key, 'search', p_cache_value, p_cache_size,
                        now() + make_interval(secs => p_ttl_seconds))
                ON CONFLICT (key) DO UPDATE SET
                    value = EXCLUDED.value, kind = EXCLUDED.kind, size_bytes = EXCLUDED.size_bytes,
                    created_at = now(), expires_at = EXCLUDED.expires_at;

                DELETE FROM bingo.cache WHERE expires_at <= now();
                DELETE FROM bingo.cache WHERE key IN (
                    SELECT ranked.key FROM (
                        SELECT c.key, sum(c.size_bytes) OVER (ORDER BY c.created_at DESC) AS running
                        FROM bingo.cache c
                    ) ranked
                    WHERE ranked.running > p_max_bytes
                );
            END IF;
        EXCEPTION WHEN OTHERS THEN
            NULL;
        END;
    END IF;

    INSERT INTO bingo.searches (
        id, visitor_id, ip_hash, referral, query_text, text_logging_opt_out,
        corpus_version, pipeline_version, mode, bm25_ids, vector_ids, result_ids,
        cache_hit, fallback, error, embedding_model, latency_ms, embedding_ms,
        retrieval_ms, result_count
    )
    SELECT
        r.id, r.visitor_id, r.ip_hash, r.referral, r.query_text, r.text_logging_opt_out,
        r.corpus_version, r.pipeline_version, r.mode, r.bm25_ids, r.vector_ids, r.result_ids,
        r.cache_hit, r.fallback, r.error, r.embedding_model, r.latency_ms, r.embedding_ms,
        r.retrieval_ms, r.result_count
    FROM jsonb_populate_record(NULL::bingo.searches, p_log) r
    ON CONFLICT (id) DO NOTHING;

    -- Opportunistic cleanup, at most once an hour. There is no pg_cron on this database.
    BEGIN
        IF bingo.bump_counter('cleanup', 'logs', date_trunc('hour', now()), 1) = 1 THEN
            DELETE FROM bingo.searches WHERE created_at < now() - interval '30 days';
            DELETE FROM bingo.feedback WHERE created_at < now() - interval '30 days';
            DELETE FROM bingo.usage_counters WHERE window_start < now() - interval '2 days';
            DELETE FROM bingo.cache WHERE expires_at <= now();
        END IF;
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;
END;
$$;

-- Save feedback only if this IP is within its limits and the search has fewer than
-- p_max_per_search feedback rows. Returns 'ok', 'limit' or 'full'.
CREATE OR REPLACE FUNCTION bingo.save_feedback(
    p_search_id uuid,
    p_kind text,
    p_movie_qid text,
    p_picked_title text,
    p_ip_hash text,
    p_minute timestamptz,
    p_day timestamptz,
    p_per_minute integer,
    p_per_day integer,
    p_max_per_search integer
)
RETURNS text
LANGUAGE plpgsql
VOLATILE
SET search_path = bingo, extensions
AS $$
BEGIN
    IF bingo.bump_counter('feedback_minute', 'ip:' || p_ip_hash, p_minute, 1) > p_per_minute THEN
        RETURN 'limit';
    END IF;
    IF bingo.bump_counter('feedback_day', 'ip:' || p_ip_hash, p_day, 1) > p_per_day THEN
        RETURN 'limit';
    END IF;

    -- Lock the search row so concurrent feedback for the same search is counted correctly.
    PERFORM 1 FROM bingo.searches s WHERE s.id = p_search_id FOR UPDATE;
    IF (SELECT count(*) FROM bingo.feedback f WHERE f.search_id = p_search_id) >= p_max_per_search THEN
        RETURN 'full';
    END IF;

    INSERT INTO bingo.feedback (search_id, kind, movie_qid, picked_title)
    VALUES (p_search_id, p_kind, p_movie_qid, p_picked_title);
    RETURN 'ok';
END;
$$;

REVOKE ALL ON FUNCTION bingo.bump_catalog_revision() FROM PUBLIC;
REVOKE ALL ON FUNCTION bingo.begin_search(text, text, text, text, timestamptz, timestamptz, integer, integer, integer) FROM PUBLIC;
REVOKE ALL ON FUNCTION bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text, text) FROM PUBLIC;
REVOKE ALL ON FUNCTION bingo.save_feedback(uuid, text, text, text, text, timestamptz, timestamptz, integer, integer, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION bingo.begin_search(text, text, text, text, timestamptz, timestamptz, integer, integer, integer) TO CURRENT_USER;
GRANT EXECUTE ON FUNCTION bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text, text) TO CURRENT_USER;
GRANT EXECUTE ON FUNCTION bingo.save_feedback(uuid, text, text, text, text, timestamptz, timestamptz, integer, integer, integer) TO CURRENT_USER;

INSERT INTO bingo.schema_migrations (version) VALUES ('0003_bingo_review_fixes')
ON CONFLICT (version) DO NOTHING;
