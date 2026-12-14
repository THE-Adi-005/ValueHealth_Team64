-- Repeatable EXPLAIN (ANALYZE, BUFFERS) benchmark for Track E blocking & lookup queries.
-- Run BEFORE applying db/002_indexes.sql and again AFTER applying db/002_indexes.sql + ANALYZE.

-- 1. Blocking Pass 1: Phonetic surname + birth year within split
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, full_name_norm, dob_norm
FROM source_records
WHERE split = 'train' AND dmeta_last = 'SM0' AND birth_year = 1985;

-- 2. Blocking Pass 2: Exact DOB + phonetic first name within split
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, full_name_norm, last_name_norm
FROM source_records
WHERE split = 'train' AND dob_norm = DATE '1985-04-12' AND dmeta_first = 'JN';

-- 3. Blocking Pass 3: Exact normalized phone lookup within split
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, full_name_norm, dob_norm
FROM source_records
WHERE split = 'train' AND phone_norm = '5552345678';

-- 4. Blocking Pass 5: Bounded fuzzy trigram name search (uses % + threshold for GIN index)
BEGIN;
SET LOCAL pg_trgm.similarity_threshold = 0.45;
EXPLAIN (ANALYZE, BUFFERS)
SELECT record_id, full_name_norm, similarity(full_name_norm, 'jonathan smith') AS sim
FROM source_records
WHERE split = 'train' AND full_name_norm % 'jonathan smith'
ORDER BY full_name_norm <-> 'jonathan smith'
LIMIT 25;
COMMIT;
