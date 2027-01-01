-- Combine the search path's database work into fewer round trips.
-- Portable: only the existing bingo schema and the extensions schema are used.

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
    subject_id text;
    v_corpus text;
    v_sha text;
    v_key text;
    v_cached jsonb;
BEGIN
    FOREACH subject_id IN ARRAY ARRAY['visitor:' || p_visitor, 'ip:' || p_ip_hash] LOOP
        IF bingo.bump_counter('search_minute', subject_id, p_minute, 1) > p_per_minute THEN
            RETURN jsonb_build_object('limit', 'minute');
        END IF;
        IF bingo.bump_counter('search_day', subject_id, p_day, 1) > p_per_day THEN
            RETURN jsonb_build_object('limit', 'day');
        END IF;
    END LOOP;
    IF bingo.bump_counter('search_day', 'global', p_day, 1) > p_global_daily THEN
        RETURN jsonb_build_object('limit', 'global');
    END IF;

    SELECT a.corpus_version, a.sha256 INTO v_corpus, v_sha
    FROM bingo.artifacts a
    WHERE a.name = 'bm25_index.json.gz';
    v_corpus := coalesce(nullif(v_corpus, ''), 'unknown');

    v_key := encode(sha256(convert_to(
        p_query_digest || ':' || octet_length(v_corpus)::text || ':' || v_corpus || ':' || p_context,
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
        'cache_key', v_key,
        'cached', v_cached
    );
END;
$$;

CREATE OR REPLACE FUNCTION bingo.search_with_details(
    p_query_embedding extensions.halfvec(1024),
    p_match_count integer,
    p_extra_ids text[]
)
RETURNS jsonb
LANGUAGE sql
STABLE
SET search_path = bingo, extensions
AS $$
    WITH v AS MATERIALIZED (
        SELECT r.qid, r.distance
        FROM bingo.match_movies(p_query_embedding, p_match_count) r
    ),
    d AS MATERIALIZED (
        SELECT m.qid, m.title, m.year, m.languages, m.directors, m."cast",
               m.intro_first_paragraph, m.wikipedia_url
        FROM bingo.movies m
        WHERE m.qid IN (SELECT v.qid FROM v UNION SELECT unnest(p_extra_ids))
    )
    SELECT jsonb_build_object(
        'vectors', coalesce((
            SELECT jsonb_agg(
                jsonb_build_object(
                    'id', d.qid,
                    'title', d.title,
                    'document', '',
                    'score', 1.0 - v.distance
                ) ORDER BY v.distance
            )
            FROM v JOIN d ON d.qid = v.qid
        ), '[]'::jsonb),
        'movies', coalesce((
            SELECT jsonb_object_agg(
                d.qid,
                jsonb_build_object(
                    'id', d.qid,
                    'title', d.title,
                    'year', d.year,
                    'languages', d.languages,
                    'directors', d.directors,
                    'cast', d."cast",
                    'intro', d.intro_first_paragraph,
                    'wikipedia_url', d.wikipedia_url
                )
            )
            FROM d
        ), '{}'::jsonb)
    );
$$;

CREATE OR REPLACE FUNCTION bingo.finish_search(
    p_log jsonb,
    p_cache_key text,
    p_cache_value jsonb,
    p_cache_size integer,
    p_ttl_seconds integer,
    p_max_bytes bigint,
    p_index_sha text
)
RETURNS void
LANGUAGE plpgsql
VOLATILE
SET search_path = bingo, extensions
AS $$
BEGIN
    IF p_cache_key IS NOT NULL THEN
        BEGIN
            -- Do not cache a result if the catalog changed while the search was running.
            IF EXISTS (
                SELECT 1 FROM bingo.artifacts a
                WHERE a.name = 'bm25_index.json.gz' AND a.sha256 = p_index_sha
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
END;
$$;

REVOKE ALL ON FUNCTION bingo.begin_search(text, text, text, text, timestamptz, timestamptz, integer, integer, integer) FROM PUBLIC;
REVOKE ALL ON FUNCTION bingo.search_with_details(extensions.halfvec, integer, text[]) FROM PUBLIC;
REVOKE ALL ON FUNCTION bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION bingo.begin_search(text, text, text, text, timestamptz, timestamptz, integer, integer, integer) TO CURRENT_USER;
GRANT EXECUTE ON FUNCTION bingo.search_with_details(extensions.halfvec, integer, text[]) TO CURRENT_USER;
GRANT EXECUTE ON FUNCTION bingo.finish_search(jsonb, text, jsonb, integer, integer, bigint, text) TO CURRENT_USER;

INSERT INTO bingo.schema_migrations (version) VALUES ('0002_bingo_search_roundtrips')
ON CONFLICT (version) DO NOTHING;
