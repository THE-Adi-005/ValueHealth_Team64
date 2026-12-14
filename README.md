# ValueHealth AI Hackathon — Track E: Patient Record Matching (`Team 64`)

Production-grade **Entity Resolution** pipeline linking fragmented patient records across heterogeneous healthcare feeds (`clinic`, `lab`, `pharmacy`, `payer`, plus extensible kickoff `telehealth` feed) into auditable unique patient entities using PostgreSQL 16 + Python 3.11 + calibrated LightGBM + anti-chaining Greedy Average-Linkage clustering.

---

## 1. Results Summary (Sealed Test & Dev — End-to-End Pairwise F1)

All metrics are computed over **all true pairs in the split** (including pairs missed by blocking as False Negatives) after freezing [DATA.md](DATA.md) at generator commit `2851c9b8bb5554aec276361d8f739b2945269d4a`:

| Split | Method | Blocking Recall | Pairwise Precision | Pairwise Recall | **Pairwise F1** | FP | FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dev (`20,061`)** | Level 1 Baseline | 0.9890 | 0.9670 | 0.8895 | **0.926631** | 732 | 2,663 |
| **Dev (`20,061`)** | **Level 2 Final (LightGBM + Greedy Avg-Linkage)** | 0.9890 | **1.0000** | **0.9941** | **0.997025** | **0** | **143** |
| **Sealed Test (`40,046`)** | Level 1 Baseline | 0.9881 | 0.9575 | 0.8912 | **0.923196** | 1,904 | 5,239 |
| **Sealed Test (`40,046`)** | **Level 2 Final (LightGBM + Greedy Avg-Linkage)** | 0.9881 | **0.9998** | **0.9938** | **0.996772** | **10** | **300** |

- **Predictions Artifact:** [predictions.csv](predictions.csv) (`40,046` sealed-test `record_id,entity_id` mappings, `14,888` unique entities, `max_cluster_size = 6`).
- **Full Evaluation & Error Analysis:** [docs/evaluation.md](docs/evaluation.md).

---

## 2. Approach & Engineering Highlights

1. **Non-Circular BYOD Data & Strict 4-Way Hygiene ([DATA.md](DATA.md)):**
   - Generated `200,000` messy synthetic records across 4 sources (`73,952` entities, `65,223` households, deliberate `~2%` twins / `~9%` households) using `Faker` + `numpy`, with `GENERATOR_ONLY_NICKNAMES` & unmodeled drift isolated from matcher lookup tables.
   - Split by **`household_id`** (`--seed 42`) into `train.csv` (`139,893`), `dev.csv` (`20,061`), and `sealed_test.csv` (`40,046`), permuting `record_id` values so ID order leaks zero entity info.
   - Model selection (`GroupKFold`), Platt calibration, blocking caps, and $\tau_{\text{merge}} = 0.35$ were tuned strictly inside `Train`; `Dev` and `Sealed Test` were never touched during training.
2. **PostgreSQL Data Layer & `EXPLAIN (ANALYZE, BUFFERS)` Proof ([docs/data_model.md](docs/data_model.md)):**
   - Lean schema ([db/001_schema.sql](db/001_schema.sql), [db/004_curation_history.sql](db/004_curation_history.sql)): immutable `source_records` (`BEFORE UPDATE OR DELETE` trigger + `split` column), `entities`, `record_entity_links` (`UNIQUE(record_id)`), `review_queue`, and `entity_link_history`.
   - Before/after query plans ([docs/plans_before.txt](docs/plans_before.txt) -> [docs/plans_after.txt](docs/plans_after.txt)) on 200k rows:
     - Pass 1 `(split, dmeta_last, birth_year)`: `58.178 ms` (`Seq Scan`) -> **`0.092 ms`** (`Index Scan`, **632×**)
     - Pass 2 `(split, dob_norm, dmeta_first)`: `37.713 ms` (`Seq Scan`) -> **`0.088 ms`** (`Index Scan`, **428×**)
     - Pass 3 `(split, phone_norm)`: `37.303 ms` (`Seq Scan`) -> **`0.133 ms`** (`Index Scan`, **280×**)
     - Pass 5 (`pg_trgm %` + `<->` Top-25): `242.922 ms` (`Seq Scan`) -> **`6.104 ms`** (`Bitmap Index Scan`, **40×**)
   - Every index in [db/002_indexes.sql](db/002_indexes.sql) verified active via `pg_stat_user_indexes` (`idx_scan > 0`).
3. **Anti-Chaining Clustering, Soft Penalties & Kickoff Extensibility:**
   - **Soft Penalties:** Moved addresses (`house_number_conflict`), DOB typos, and partial member IDs are learned features, not brittle hard vetoes; compound veto triggers only on impossible `M` vs `F` gender + name/DOB+phone contradictions.
   - **Greedy Average-Linkage Clustering:** Connected components (`max_comp_size=150` fallback guard) -> exact average-linkage merging treating unblocked cross-pairs as `0.0`, slashing `40k` false merges from `222` (Naive CC) down to **`10`** (`max_cluster_size = 6`).
   - **Kickoff Ready:** `SourceAdapterRegistry` + `extra_attributes JSONB` + `incremental.py` links late 5th-source batches into active entities via indexed Postgres queries without full reclustering.

---

## 3. One-Command Fresh-Clone Run

> **Prerequisites:** Python **3.11**, Docker Desktop. Default ports use `5433` (Postgres) and `8008` (API) to avoid common `5432`/`8000` collisions.

```powershell
# 1. Setup config & Python 3.11 environment
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Start PostgreSQL 16
docker compose up -d db

# 3. Run full fresh-clone pipeline (generate 200k -> split -> schema/indexes -> train -> eval sealed_test -> validate predictions.csv)
.\.venv\Scripts\python.exe -m src.matching.run_pipeline --mode full --split sealed_test --pred-out predictions.csv

# 4. Run full automated test suite (14 tests: unit, DB trigger/constraints, incremental 5th source, ACID merge/unmerge, FastAPI smoke)
.\.venv\Scripts\python.exe -m pytest tests -v

# 5. Start FastAPI service (OpenAPI docs at http://localhost:8008/docs)
.\.venv\Scripts\uvicorn.exe src.api.app:app --host 0.0.0.0 --port 8008
```

---

## 4. Documentation Map
- [DATA.md](DATA.md) — BYOD generator method, frozen generator SHA, sorted-CSV SHA-256 checksums, known gaps
- [AI_USAGE.md](AI_USAGE.md) — AI tools used and 6 concrete bugs caught & fixed
- [docs/architecture.md](docs/architecture.md) — End-to-end architecture & design decisions
- [docs/data_model.md](docs/data_model.md) — Store choice, lean schema, `EXPLAIN ANALYZE` evidence, 50M partitioning trade-offs
- [docs/api.md](docs/api.md) — REST endpoints (`/health`, `/version`, `/match`, `/review-queue`, `/entities/merge|unmerge`)
- [docs/evaluation.md](docs/evaluation.md) — CV comparison, Baseline vs Final lift, Naive CC vs Greedy Average-Linkage, error analysis
- [docs/runbook.md](docs/runbook.md) — Setup, test commands, troubleshooting
- [docs/limitations.md](docs/limitations.md) — Honest limitations & trade-offs

---

## 5. Team Contributions (`Team 64` — 2 Members)
- **Member 1 (`Adithya R` — Data Layer, Infra, Blocking, Incremental & API):** Docker & `.env.example`, PostgreSQL schema/immutability trigger/indexes/curation migration (`db/`), `SourceAdapterRegistry`, placeholder nulling & Metaphone normalization (`src/ingestion/`), `EXPLAIN (ANALYZE, BUFFERS)` benchmarks, split-isolated blocking (`blocking.py`), incremental late-batch linker (`incremental.py`), ACID merge/unmerge (`curation.py`), contingency-table evaluation & error analysis (`src/eval/`), FastAPI service (`src/api/`), DB/API `pytest` suites, and repo documentation.
- **Member 2 (BYOD Data Gen, Split, Features, ML & Clustering):** Deterministic 200k BYOD generator (`generate_data.py`), household-disjoint seeded splitter (`split_data.py`) & `DATA.md` SHA freeze, vectorized `RapidFuzz` pairwise features & compound veto (`features.py`), `GroupKFold` LightGBM vs LogReg + OOF calibration (`model.py`), anti-chaining Greedy Average-Linkage clustering & runtime guards (`clustering.py`), review-queue scoring (`review.py`), and `AI_USAGE.md` validation logs.
