-- Incremental migration file reserved for the 09:00 kickoff data-layer change
-- (e.g., adding a promoted index or explicit column for the 5th source without schema rewrite).
-- Example pattern:
-- ALTER TABLE source_records ADD COLUMN IF NOT EXISTS kickoff_field TEXT;
-- CREATE INDEX IF NOT EXISTS idx_sr_split_kickoff_field ON source_records (split, kickoff_field) WHERE kickoff_field IS NOT NULL;
SELECT 1;
