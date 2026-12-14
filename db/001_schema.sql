-- Track E: Patient Record Matching — Core Lean Schema
-- Enforces split isolation, source immutability, 1-record-to-1-entity links, and review traceability.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Immutable source records (raw + deterministic normalized blocking keys)
CREATE TABLE IF NOT EXISTS source_records (
    record_id TEXT PRIMARY KEY,
    source_system TEXT NOT NULL CHECK (char_length(btrim(source_system)) > 0),
    split TEXT NOT NULL CHECK (split IN ('train', 'dev', 'sealed_test', 'late_batch')),
    batch_id TEXT NOT NULL DEFAULT 'initial',
    record_date DATE,

    -- Raw fields exactly as ingested from source systems
    raw_name TEXT,
    raw_dob TEXT,
    raw_gender TEXT,
    raw_phone TEXT,
    raw_address TEXT,
    raw_member_id TEXT,

    -- Extensible payload for kickoff 5th source extra fields
    extra_attributes JSONB NOT NULL DEFAULT '{}'::jsonb,

    -- Normalized fields & precomputed Double Metaphone keys (placeholders nulled)
    first_name_norm TEXT,
    middle_name_norm TEXT,
    last_name_norm TEXT,
    full_name_norm TEXT,
    dmeta_first TEXT,
    dmeta_last TEXT,
    dob_norm DATE,
    birth_year SMALLINT CHECK (birth_year IS NULL OR birth_year BETWEEN 1900 AND 2030),
    birth_month SMALLINT CHECK (birth_month IS NULL OR birth_month BETWEEN 1 AND 12),
    birth_day SMALLINT CHECK (birth_day IS NULL OR birth_day BETWEEN 1 AND 31),
    gender_norm TEXT NOT NULL DEFAULT 'U' CHECK (gender_norm IN ('M', 'F', 'O', 'U')),
    phone_norm TEXT,
    address_norm TEXT,
    house_number_norm TEXT,
    postal_code TEXT,
    member_id_norm TEXT,

    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Enforce immutability of source_records at the DB level
CREATE OR REPLACE FUNCTION prevent_source_records_mutation()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'source_records is immutable: % is forbidden on record_id=%', TG_OP, OLD.record_id;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_source_records_immutable ON source_records;
CREATE TRIGGER trg_source_records_immutable
BEFORE UPDATE OR DELETE ON source_records
FOR EACH ROW EXECUTE FUNCTION prevent_source_records_mutation();

-- 2. Unique resolved patient entities
CREATE TABLE IF NOT EXISTS entities (
    entity_id TEXT PRIMARY KEY,
    split TEXT NOT NULL CHECK (split IN ('train', 'dev', 'sealed_test', 'late_batch')),
    canonical_name TEXT,
    canonical_dob DATE,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'merged', 'retired')),
    merged_into_entity_id TEXT REFERENCES entities(entity_id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Record-to-entity link table (strictly 1 entity per source record at a time)
CREATE TABLE IF NOT EXISTS record_entity_links (
    link_id BIGSERIAL PRIMARY KEY,
    record_id TEXT NOT NULL UNIQUE REFERENCES source_records(record_id),
    entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    match_score DOUBLE PRECISION NOT NULL CHECK (match_score >= 0.0 AND match_score <= 1.0),
    rule_or_model_version TEXT NOT NULL CHECK (char_length(btrim(rule_or_model_version)) > 0),
    decision_source TEXT NOT NULL CHECK (
        decision_source IN ('auto', 'singleton', 'review', 'manual_merge', 'manual_unmerge')
    ),
    decision_reason TEXT,
    linked_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. Review queue for uncertain / conflicted candidate pairs
CREATE TABLE IF NOT EXISTS review_queue (
    review_id BIGSERIAL PRIMARY KEY,
    split TEXT NOT NULL CHECK (split IN ('train', 'dev', 'sealed_test', 'late_batch')),
    record_id_1 TEXT NOT NULL REFERENCES source_records(record_id),
    record_id_2 TEXT NOT NULL REFERENCES source_records(record_id),
    match_score DOUBLE PRECISION NOT NULL CHECK (match_score >= 0.0 AND match_score <= 1.0),
    reason_code TEXT NOT NULL CHECK (char_length(btrim(reason_code)) > 0),
    reason_detail TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved_match', 'rejected_match')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ,
    CHECK (record_id_1 < record_id_2),
    UNIQUE (record_id_1, record_id_2)
);
