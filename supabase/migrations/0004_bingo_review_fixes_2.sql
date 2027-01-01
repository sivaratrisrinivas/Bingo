-- Second review fixes. Everything stays in schema bingo.

DROP TRIGGER IF EXISTS bingo_artifacts_revision ON bingo.artifacts;
DROP TRIGGER IF EXISTS bingo_artifacts_revision_insert ON bingo.artifacts;
DROP TRIGGER IF EXISTS bingo_artifacts_revision_update ON bingo.artifacts;
DROP TRIGGER IF EXISTS bingo_artifacts_revision_delete ON bingo.artifacts;

CREATE TRIGGER bingo_artifacts_revision_insert
AFTER INSERT ON bingo.artifacts
FOR EACH ROW WHEN (NEW.name = 'bm25_index.json.gz')
EXECUTE FUNCTION bingo.bump_catalog_revision();

CREATE TRIGGER bingo_artifacts_revision_update
AFTER UPDATE ON bingo.artifacts
FOR EACH ROW WHEN (OLD.name = 'bm25_index.json.gz' OR NEW.name = 'bm25_index.json.gz')
EXECUTE FUNCTION bingo.bump_catalog_revision();

CREATE TRIGGER bingo_artifacts_revision_delete
AFTER DELETE ON bingo.artifacts
FOR EACH ROW WHEN (OLD.name = 'bm25_index.json.gz')
EXECUTE FUNCTION bingo.bump_catalog_revision();

ALTER TABLE bingo.feedback ADD COLUMN IF NOT EXISTS request_id uuid;
CREATE UNIQUE INDEX IF NOT EXISTS feedback_request_id_idx ON bingo.feedback (request_id);

-- Changing a function's return type requires dropping it first.
DROP FUNCTION IF EXISTS bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text, text);
DROP FUNCTION IF EXISTS bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text, text, boolean, boolean, bigint);
DROP FUNCTION IF EXISTS bingo.save_feedback(uuid, text, text, text, text, timestamptz, timestamptz, integer, integer, integer);
DROP FUNCTION IF EXISTS bingo.save_feedback(uuid, text, text, text, text, timestamptz, timestamptz, integer, integer, integer, uuid);

CREATE OR REPLACE FUNCTION bingo.finish_search(
    p_log jsonb,
    p_cache_key text,
    p_cache_value jsonb,
    p_cache_size integer,
    p_ttl_seconds integer,
    p_max_bytes bigint,
    p_index_sha text,
    p_catalog_revision text,
    p_write_logs boolean DEFAULT true,
    p_check_size boolean DEFAULT false,
    p_write_limit bigint DEFAULT 419430400
)
RETURNS bigint
LANGUAGE plpgsql
VOLATILE
SET search_path = bingo, extensions
AS $$
DECLARE
    v_size bigint;
    v_write_logs boolean := coalesce(p_write_logs, true);
BEGIN
    IF p_check_size THEN
        v_size := pg_database_size(current_database());
        v_write_logs := v_size <= p_write_limit;
    END IF;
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

    IF v_write_logs THEN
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
    END IF;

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
    RETURN v_size;
END;
$$;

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
    p_max_per_search integer,
    p_request_id uuid
)
RETURNS text
LANGUAGE plpgsql
VOLATILE
SET search_path = bingo, extensions
AS $$
BEGIN
    -- Lock the search row so retries and concurrent feedback are counted correctly.
    PERFORM 1 FROM bingo.searches s WHERE s.id = p_search_id FOR UPDATE;
    IF EXISTS (SELECT 1 FROM bingo.feedback f WHERE f.request_id = p_request_id) THEN
        RETURN 'ok';
    END IF;

    IF bingo.bump_counter('feedback_minute', 'ip:' || p_ip_hash, p_minute, 1) > p_per_minute THEN
        RETURN 'limit';
    END IF;
    IF bingo.bump_counter('feedback_day', 'ip:' || p_ip_hash, p_day, 1) > p_per_day THEN
        RETURN 'limit';
    END IF;

    IF (SELECT count(*) FROM bingo.feedback f WHERE f.search_id = p_search_id) >= p_max_per_search THEN
        RETURN 'full';
    END IF;

    INSERT INTO bingo.feedback (search_id, kind, movie_qid, picked_title, request_id)
    VALUES (p_search_id, p_kind, p_movie_qid, p_picked_title, p_request_id);
    RETURN 'ok';
END;
$$;

REVOKE ALL ON FUNCTION bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text, text, boolean, boolean, bigint) FROM PUBLIC;
REVOKE ALL ON FUNCTION bingo.save_feedback(uuid, text, text, text, text, timestamptz, timestamptz, integer, integer, integer, uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text, text, boolean, boolean, bigint) TO CURRENT_USER;
GRANT EXECUTE ON FUNCTION bingo.save_feedback(uuid, text, text, text, text, timestamptz, timestamptz, integer, integer, integer, uuid) TO CURRENT_USER;

INSERT INTO bingo.schema_migrations (version) VALUES ('0004_bingo_review_fixes_2')
ON CONFLICT (version) DO NOTHING;
