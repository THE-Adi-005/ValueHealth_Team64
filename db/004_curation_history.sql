-- Stretch Curation Audit Table: preserves append-only history for ACID merge/unmerge operations.

CREATE TABLE IF NOT EXISTS entity_link_history (
    history_id BIGSERIAL PRIMARY KEY,
    record_id TEXT NOT NULL REFERENCES source_records(record_id),
    old_entity_id TEXT REFERENCES entities(entity_id),
    new_entity_id TEXT NOT NULL REFERENCES entities(entity_id),
    action TEXT NOT NULL CHECK (action IN ('merge', 'unmerge', 'review_approve')),
    actor TEXT NOT NULL DEFAULT 'api',
    changed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_link_history_record ON entity_link_history (record_id);
