-- Track E: Blocking & Lookup Indexes (Every index maps directly to a live query)
-- All blocking B-tree indexes lead with `split` to guarantee split-isolated candidate generation.

CREATE INDEX IF NOT EXISTS idx_sr_split_dmeta_last_byear
    ON source_records (split, dmeta_last, birth_year)
    WHERE dmeta_last IS NOT NULL AND birth_year IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_sr_split_dob_dmeta_first
    ON source_records (split, dob_norm, dmeta_first)
    WHERE dob_norm IS NOT NULL AND dmeta_first IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_sr_split_phone
    ON source_records (split, phone_norm)
    WHERE phone_norm IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_sr_split_member_id
    ON source_records (split, member_id_norm)
    WHERE member_id_norm IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_sr_split_postal_dmeta_last
    ON source_records (split, postal_code, dmeta_last)
    WHERE postal_code IS NOT NULL AND dmeta_last IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_sr_full_name_trgm
    ON source_records USING GIN (full_name_norm gin_trgm_ops)
    WHERE full_name_norm IS NOT NULL;

-- Operational lookup indexes for entity cluster fetch & review queue filtering
CREATE INDEX IF NOT EXISTS idx_links_entity_id
    ON record_entity_links (entity_id);

CREATE INDEX IF NOT EXISTS idx_review_queue_split_status
    ON review_queue (split, status);
