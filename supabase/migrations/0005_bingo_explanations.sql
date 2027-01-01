-- Additive columns for AI explanation logging, cost tracking, and fallback visibility.
-- Everything stays in schema bingo.

ALTER TABLE bingo.searches
    ADD COLUMN IF NOT EXISTS explanation text,
    ADD COLUMN IF NOT EXISTS explanation_source text,
    ADD COLUMN IF NOT EXISTS explanation_model text,
    ADD COLUMN IF NOT EXISTS explanation_input_tokens integer,
    ADD COLUMN IF NOT EXISTS explanation_output_tokens integer,
    ADD COLUMN IF NOT EXISTS explanation_cost_usd double precision,
    ADD COLUMN IF NOT EXISTS explanation_list_cost_usd double precision,
    ADD COLUMN IF NOT EXISTS explanation_price_version text,
    ADD COLUMN IF NOT EXISTS explanation_fallback_reason text,
    ADD COLUMN IF NOT EXISTS explanation_ms integer;

INSERT INTO bingo.schema_migrations (version) VALUES ('0005_bingo_explanations')
ON CONFLICT (version) DO NOTHING;
