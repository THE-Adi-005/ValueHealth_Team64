# Architecture — Track E: Patient Record Matching

## 1. System Overview
The system resolves duplicate patient identities across heterogeneous healthcare sources (`clinic`, `lab`, `pharmacy`, `payer`, plus extensible `telehealth`/kickoff feeds) into unique canonical entities with full auditability, uncertainty routing, and incremental linking.

```text
  [CSV / API / Late Batch]
             │
             ▼
  SourceAdapterRegistry  (src/ingestion/adapters.py)
   ├─ format-specific column & date parsing
   └─ unexpected fields -> extra_attributes JSONB
             │
             ▼
  Deterministic Normalizer  (src/ingestion/normalize.py)
   ├─ placeholder nulling ("0000000000", "UNKNOWN", "1900-01-01")
   ├─ "Last, First" reorder, title/suffix strip, address tokens, partial ID unmasking
   └─ jellyfish.metaphone phonetic keys (dmeta_first, dmeta_last)
             │
             ▼
  PostgreSQL 16 (src/ingestion/loader.py, db/001_schema.sql, db/002_indexes.sql)
   ├─ source_records (immutable trigger, split-isolated, composite B-tree + pg_trgm GIN)
   ├─ entities + record_entity_links (UNIQUE(record_id), score & model version)
   ├─ review_queue (CHECK record_id_1 < record_id_2)
   └─ entity_link_history (append-only ACID merge/unmerge audit log)
             │
             ▼
  Split-Isolated Blocking  (src/matching/blocking.py)
   ├─ Passes 1-4: SQL self-joins enforcing a.split = b.split & adaptive block caps
   ├─ Pass 5: bounded rapidfuzz + masked ID suffix + swapped MM/DD DOB buckets
   └─ Live API/Incremental: indexed single-record SQL + pg_trgm (% + <->) lookup
             │
             ▼
  Pairwise Classifier & Calibration  (src/matching/features.py, model.py)
   ├─ 32 RapidFuzz + NumPy domain & soft-conflict features (no ground-truth/household leaks)
   ├─ GroupKFold LightGBM vs LogisticRegression -> Platt sigmoid calibration
   └─ Compound contradiction veto (M vs F + low first name / non-matching DOB+phone)
             │
             ▼
  Anti-Chaining Clustering & Serving  (src/matching/clustering.py, incremental.py, review.py, api/)
   ├─ Connected components -> max_comp_size=150 split guard -> Greedy Average-Linkage
   ├─ Borderline / twin-risk pairs -> review_queue
   └─ FastAPI (/health, /version, /match, /review-queue, /entities/merge, /entities/unmerge)
```

## 2. Key Architectural Decisions
- **Split Isolation at the DB Layer:** `source_records.split` prevents cross-split candidate generation and block-size distortion; all blocking B-tree indexes lead with `split`.
- **Non-Circular Evaluation:** `generate_data.py` keeps generator-only nicknames and unmodeled drift separate from `features.py`; training uses `GroupKFold` by `household_id`, keeping `dev` untouched during tuning and `sealed_test` locked for baseline vs final evaluation.
- **Kickoff Extensibility:** `SourceAdapterRegistry` registers new feeds without modifying pipeline code, `extra_attributes JSONB` stores extra columns without breaking schema invariants, and `incremental.py` links late batches using indexed Postgres queries without full reclustering.
