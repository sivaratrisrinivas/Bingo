-- Additive claim timestamp so an abandoned explanation claim can be reclaimed.
-- Everything stays in schema bingo.

ALTER TABLE bingo.searches
    ADD COLUMN IF NOT EXISTS explanation_claimed_at timestamptz;

INSERT INTO bingo.schema_migrations (version) VALUES ('0006_bingo_explanation_claims')
ON CONFLICT (version) DO NOTHING;
