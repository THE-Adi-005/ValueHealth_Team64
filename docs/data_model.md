# Data Model, Indexing & Partitioning Rationale

## 1. Store Selection & Justification
- **Chosen Store:** **PostgreSQL 16** (`postgres:16-alpine`) with `pg_trgm 1.6`.
- **Why Relational (PostgreSQL) Over NoSQL:**
  1. Deterministic blocking passes rely on **composite multi-column partial B-tree indexes** (`(split, dmeta_last, birth_year)`, `(split, dob_norm, dmeta_first)`) and **trigram GIN indexes** (`full_name_norm gin_trgm_ops`).
  2. Data integrity requires strict `UNIQUE(record_id)` (1 record -> 1 entity at a time), `CHECK` constraints (`split`, `gender_norm`, `match_score ∈ [0,1]`, `record_id_1 < record_id_2`), foreign keys, and a database-level immutability trigger (`BEFORE UPDATE OR DELETE`).
  3. Transactional entity curation (`merge_entities`, `unmerge_record`) requires multi-table **ACID transactions** (`record_entity_links` + `entities` + `entity_link_history`) and deterministic row locking (`ORDER BY entity_id FOR UPDATE`).

## 2. Lean Schema ([db/001_schema.sql](file:///f:/ValueHealthAI/db/001_schema.sql), [db/004_curation_history.sql](file:///f:/ValueHealthAI/db/004_curation_history.sql))
- **`source_records`** *(immutable raw + deterministic normalized keys)*: `record_id` PK, `source_system`, `split` (`train | dev | sealed_test | late_batch`), `batch_id`, `record_date`, raw fields, `extra_attributes JSONB` (for kickoff 5th-source fields), materialized normalized fields & `jellyfish.metaphone` keys (`dmeta_first`, `dmeta_last`). Protected by `trg_source_records_immutable` rejecting `UPDATE`/`DELETE`.
- **`entities`**: `entity_id` PK, `split`, `canonical_name`, `canonical_dob`, `status` (`active | merged | retired`), `merged_into_entity_id` FK.
- **`record_entity_links`**: `link_id` PK, `record_id UNIQUE NOT NULL REFERENCES source_records`, `entity_id NOT NULL REFERENCES entities`, `match_score` (`CHECK 0..1`), `rule_or_model_version`, `decision_source`, `decision_reason`.
- **`review_queue`**: `review_id` PK, `split`, `record_id_1 < record_id_2` (`UNIQUE(record_id_1, record_id_2)`), `match_score`, `reason_code`, `reason_detail`, `status` (`pending | approved_match | rejected_match`).
- **`entity_link_history`** *(stretch audit log)*: append-only `merge`/`unmerge`/`review_approve` history.

*(Note: `true_entity_id` and `household_id` are never stored in PostgreSQL; they live solely in evaluation-only `ground_truth.csv`.)*

## 3. Indexing Strategy & `EXPLAIN (ANALYZE, BUFFERS)` Evidence
Every index in [db/002_indexes.sql](file:///f:/ValueHealthAI/db/002_indexes.sql) uses a `WHERE ... IS NOT NULL` partial predicate and leads with `split` so blocking queries stay isolated within splits:

| Blocking Query (on 200,000-row table) | BEFORE (No Non-PK Index) | AFTER ([db/002_indexes.sql](file:///f:/ValueHealthAI/db/002_indexes.sql)) | Speedup |
| :--- | :--- | :--- | ---: |
| Pass 1: `(split, dmeta_last, birth_year)` | `Parallel Seq Scan` (`58.178 ms`, 7,599 buffers) | `Index Scan` (`idx_sr_split_dmeta_last_byear`, **`0.092 ms`**, 13 buffers) | **632×** |
| Pass 2: `(split, dob_norm, dmeta_first)` | `Parallel Seq Scan` (`37.713 ms`, 7,599 buffers) | `Index Scan` (`idx_sr_split_dob_dmeta_first`, **`0.088 ms`**, 8 buffers) | **428×** |
| Pass 3: `(split, phone_norm)` | `Parallel Seq Scan` (`37.303 ms`, 7,599 buffers) | `Index Scan` (`idx_sr_split_phone`, **`0.133 ms`**, 7 buffers) | **280×** |
| Pass 5: `pg_trgm` `%` + `<->` Top-25 (`0.45`) | `Parallel Seq Scan` (`242.922 ms`, 7,673 buffers) | `Bitmap Index Scan` (`idx_sr_full_name_trgm`, **`6.104 ms`**, 221 buffers) | **40×** |

Full raw query plans live in [docs/plans_before.txt](file:///f:/ValueHealthAI/docs/plans_before.txt) and [docs/plans_after.txt](file:///f:/ValueHealthAI/docs/plans_after.txt). All blocking indexes verified active via `pg_stat_user_indexes` (`idx_scan > 0` across all 7 indexes after running blocking).

## 4. Partitioning Design at Scale (50M+ Rows)
- **Recommended Strategy:** List-partition `source_records` by `split` first (zero cross-split scans), and at 50M+ production scale, hash-partition by `birth_year` or `dmeta_last` (NOT `source_system`) when running parallel intra-partition blocking, plus a **cross-partition secondary pass** on `phone_norm`/`member_id_norm`.
- **Cross-Partition Trade-off:** Partitioning by `source_system` makes single-source loads/archives fast, **but** true patient matches overwhelmingly span different source systems (`clinic <-> lab <-> pharmacy`), so independent per-partition matching misses cross-source pairs unless a global blocking pass reconciles across partitions. Similarly, partitioning by `birth_year` misses the ~4% of pairs with `birth_year` typos unless adjacent year partitions are probed.
