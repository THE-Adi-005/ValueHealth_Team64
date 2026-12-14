# Track E: Patient Record Matching — Battle-Tested Step-by-Step Build Plan

> **Governing Rules:** [context.txt](file:///f:/ValueHealthAI/context.txt) | **Official Spec:** [AI_ML_Intern_Hiring_Hackathon___Value Health.pdf](file:///f:/ValueHealthAI/AI_ML_Intern_Hiring_Hackathon___Value%20Health.pdf)
> **Metric:** Pairwise F1 lift over baseline on a **sealed test set** (plus full-split Precision & Recall including missed-blocking pairs)
> **Runtime:** Python `3.11` (`3.11.9` local / `python:3.11-slim` Docker) + PostgreSQL 16 | **Stretch Cutoff:** `15:00` | **Dev Rehearsal:** `15:30` | **Freeze:** `18:00` Dec 15

---

## 0. Critical Design Invariants Locked Upfront

1. **Cross-Split Isolation in PostgreSQL (`split` Column):**
   - Putting 200k records in one table without split filtering creates cross-split false pairs and distorts block sizes.
   - `source_records` includes `split TEXT NOT NULL CHECK (split IN ('train', 'dev', 'sealed_test'))` (plus `'late_batch'` on kickoff). **Every blocking query enforces `a.split = b.split`**, and composite blocking indexes lead with `split`.
   - `household_id` and `true_entity_id` NEVER enter `source_records` or ML features—kept strictly in evaluation-only `ground_truth.csv`.
2. **Zero Optimism Bias & Non-Circular Two-Commit Freeze:**
   - **Commit 1:** Commit pinned `requirements.txt` (Faker, numpy, pandas, etc.), `generate_data.py`, and `split_data.py`. Generate **sorted CSVs** (`train_140k.csv`, `dev_20k.csv`, `sealed_test_40k.csv`, `ground_truth.csv`) and compute SHA-256 checksums on those sorted CSVs.
   - **Commit 2:** Commit `DATA.md` recording **Commit 1's Git SHA** + sorted-CSV SHA-256 checksums (never a self-referential hash!).
   - Tune models, calibration, $\tau_{\text{merge}}$, **AND blocking caps** strictly on `Train (140k)` (`GroupKFold` + `40k`-density Train slices). `Dev (20k)` stays untouched for milestone checks & error analysis; `Sealed Test (40k)` runs only for Baseline anchor + Final submission.
   - Keep generator nickname/phonetic pools **partly disjoint** from matcher features, include unmodeled noise, and state deliberate twin (`~2%`) / household (`~8–10%`) stress ratios + Track E BYOD sizing in `DATA.md`.
3. **Compute Budget, Python 3.11 Wheels & Runtime Guards:**
   - Compute Double Metaphone **once in Python (`jellyfish`) during ingestion** (`dmeta_first`, `dmeta_last`) for fast B-tree indexing; vectorize pairwise features via `rapidfuzz` + NumPy.
   - Enforce candidate pair budget (**`<= 2.5M` on 140k train**, **`<= 300k` on 20k dev**, **`<= 800k` on 40k sealed test**) using proportional block caps (`max(30, int(0.001 * N_split))` + secondary-key splitting) tuned on a Train slice.
   - Time the `pg_trgm` GIN pass (`SET LOCAL pg_trgm.similarity_threshold` + `%` / `<->` top-K bounded lookup) early so it never stalls the pipeline.
4. **Soft Penalties + Explicit Greedy Clustering + Component-Size Guard:**
   - Old address (`house_number_conflict`), DOB distance, and partial member-ID differences are **learned features / soft penalties** (never standalone hard vetoes). Hard veto applies only to near-impossible compound contradictions (e.g., `M` vs `F` gender conflict AND `first_jw < 0.70` AND `member_id_exact == 0`).
   - Partition non-vetoed edges ($p_{uv} \ge \tau_{\text{cand}}$) into weakly connected components. **Guard:** if any component exceeds `max_comp_size = 150`, raise `tau_cand` locally in `+0.10` increments until bounded. Then run **Greedy Average-Linkage Agglomerative Clustering** (non-candidate pairs = `0.0`, vetoed = $-\infty$), stopping when best cross-cluster average $< \tau_{\text{merge}}$ or `max_cluster_size = 20`.

---

## 1. Balanced 2-Member Ownership (Parallelized End-to-End)

| Member | Primary Ownership & Git Commits |
| :--- | :--- |
| **Member 1 (Data, Infra, Blocking, Incremental & API)** | `docker-compose.yml`, `.env.example`, `db/001_schema.sql` (`split` column + `BEFORE UPDATE OR DELETE` immutability trigger + `UNIQUE`/`CHECK`), `db/002_indexes.sql`, `db/003_migrations.sql`, `explain_plans.sql`, `SourceAdapterRegistry` (`clinic`, `lab`, `pharmacy`, `payer` + `source_5`), `normalize.py` (placeholder nulling + `jellyfish` Double Metaphone), `loader.py`, `blocking.py` (5-pass split-isolated + early trigram timing), `incremental.py`, `metrics.py`, `error_analysis.py`, FastAPI (`/health`, `/version`, `/match`, `/review-queue`, `/entities/*`), DB/API `pytest` suite, `README.md` & `docs/`. |
| **Member 2 (BYOD Data, Split, Features, ML & Clustering)** | `generate_data.py` (`5k` stub + `200k` BYOD + `source_5` / late batch), `split_data.py` (household-disjoint sorted CSVs + `dev_pairs.csv`), `DATA.md` (with frozen Commit 1 SHA + sorted CSV SHA-256s), `features.py` (vectorized `rapidfuzz` + soft conflict features), `model.py` (`GroupKFold` LightGBM vs LogReg + OOF 40k-density calibration), `clustering.py` (connected-component guard + greedy average-linkage + $\tau_{\text{merge}}$ tuning), `review.py`, `AI_USAGE.md`. |

---

## 2. Target Repository Layout (Inside `f:\ValueHealthAI`)

```text
├── .gitignore                  # Excludes .venv, __pycache__, huge raw CSVs if needed, rules PDF
├── .env.example                # DB credentials, model paths, thresholds (ZERO real secrets)
├── docker-compose.yml          # postgres:16 (pg_trgm) + app service (python:3.11-slim)
├── Dockerfile                  # Python 3.11.9 slim image for reproducible serving/runs
├── requirements.txt            # Strictly pinned Python 3.11 dependencies (Faker, numpy, pandas, etc.)
├── DATA.md                     # Commit 1 SHA, sorted CSV SHA-256s, fields, known gaps, split proof
├── AI_USAGE.md                 # AI tools used + 3 concrete AI mistakes caught & fixed
├── README.md                   # One-command fresh-clone run, metrics, query plans, team attribution
├── db/
│   ├── 001_schema.sql          # source_records (split + immutability trigger), entities, links, review_queue
│   ├── 002_indexes.sql         # Composite B-tree (split, ...) + pg_trgm GIN index
│   ├── 003_migrations.sql      # Incremental migration for kickoff 5th source / DB change
│   └── explain_plans.sql       # Repeatable before/after EXPLAIN (ANALYZE, BUFFERS) on blocking queries
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── generate_data.py    # 5k stub + 200k BYOD generator + source_5/late-batch simulator
│   │   └── split_data.py       # Seeded household-disjoint train(140k)/dev(20k)/sealed_test(40k) sorted CSVs
│   ├── ingestion/
│   │   ├── adapters.py         # SourceAdapterRegistry (clinic, lab, pharmacy, payer + source_5)
│   │   ├── normalize.py        # Canonical formatting, placeholder nulling, jellyfish Double Metaphone
│   │   └── loader.py           # Parameterized COPY/insert + incremental batch loader
│   ├── matching/
│   │   ├── blocking.py         # Split-isolated 5-pass SQL blocking + adaptive cap + trigram top-K guard
│   │   ├── features.py         # Vectorized rapidfuzz + NumPy domain/conflict features
│   │   ├── model.py            # GroupKFold LightGBM vs LogReg + OOF calibration
│   │   ├── clustering.py       # Component-size guard + greedy average-linkage + compound veto
│   │   ├── incremental.py      # Indexed late-batch entity assignment without full rerun
│   │   └── review.py           # Uncertainty band & conflict routing with reason codes
│   ├── api/
│   │   ├── app.py              # FastAPI (/health, /version, /match, /review-queue, merge/unmerge)
│   │   └── schemas.py          # Pydantic validation
│   └── eval/
│       ├── metrics.py          # Full-split Pairwise P/R/F1 (missed blocking = FN) + blocking recall
│       └── error_analysis.py   # False merges & missed links by source pair and field
├── tests/                      # Unit + immutability trigger + clustering + API smoke tests
└── docs/                       # architecture.md, data_model.md, api.md, evaluation.md, runbook.md, limitations.md
```

---

## 3. Concrete Execution Schedule (Realistic 2-Person Timing)

### Phase 0 — Tonight (`22:10–23:45`): Repo, Schema, BYOD Generator & Two-Commit Data Freeze
*(Keep tonight tightly focused on Schema + Generator + Frozen Split so morning starts ready to load & model.)*
1. **Repo, Python 3.11 `.venv` & Postgres (`22:10–22:35`):**
   - `git init` in `f:\ValueHealthAI`, `.gitignore`, `.env.example`, pinned `requirements.txt` (on **Python 3.11.9**), `docker-compose.yml` (`postgres:16`), `AI_USAGE.md`.
   - Start Postgres (`docker compose up -d db`) and verify `CREATE EXTENSION IF NOT EXISTS pg_trgm;`.
2. **Schema & BYOD Generator (`22:35–23:25`, Parallel):**
   - **Member 1:** Write `db/001_schema.sql` (`source_records` with `split` column + `BEFORE UPDATE OR DELETE` immutability trigger, `entities`, `record_entity_links` with `UNIQUE(record_id)`, `review_queue`, `CHECK` constraints) + `SourceAdapterRegistry` (`clinic`, `lab`, `pharmacy`, `payer`) + `normalize.py` (placeholder nulling + `jellyfish` Double Metaphone) + `loader.py` + `5k` stub fixture verification.
   - **Member 2:** Write `src/data/generate_data.py` (`200k` records, partly disjoint corruption pools, `~2%` twins, `~8–10%` households, evaluation-only `ground_truth.csv`) + `src/data/split_data.py` (`--seed 42`, household-disjoint `140k train / 20k dev / 40k sealed_test` sorted by `record_id`).
3. **Two-Commit Data Freeze (`23:25–23:45`):**
   - **Commit 1:** Commit pinned `requirements.txt`, `generate_data.py`, `split_data.py`, `001_schema.sql`, and initial adapters/normalizer.
   - Run generator + split locally -> generate sorted CSVs + compute SHA-256 checksums.
   - **Commit 2:** Commit `DATA.md` containing **Commit 1's exact Git SHA**, sorted-CSV SHA-256 checksums, deliberate stress-test ratios, and Track E BYOD sizing rationale.

---

### Phase 1 — Morning (`08:30–11:15`): Load 200k, Query Plans, Kickoff Twists & Level 1 Baseline
1. **Load 200k + Capture BEFORE/AFTER Plans (`08:30–09:15`, Member 1):**
   - Load all 200,000 rows into `source_records` **without non-PK indexes**.
   - Run `db/explain_plans.sql` (`EXPLAIN (ANALYZE, BUFFERS)`) on the blocking & lookup queries -> record **BEFORE** sequential-scan plans.
   - Apply `db/002_indexes.sql` (composite B-tree indexes leading with `split`, plus `GIN (full_name_norm gin_trgm_ops)`), run `ANALYZE source_records;`, capture **AFTER** plans, and **benchmark the `pg_trgm` pass early** (`SET LOCAL pg_trgm.similarity_threshold` + `%` / `<->` top-K bounded lookup) so runtime stays fast. Verify `pg_stat_user_indexes`.
2. **At `09:00–10:15` Kickoff — Lock GitHub & Absorb Twist (Both):**
   - Push to GitHub and submit repo link before `10:15`.
   - Register the real kickoff **5th source** in `SourceAdapterRegistry`, add the **late-batch** test hook, and apply the kickoff data-layer change via `db/003_migrations.sql`.
3. **Split-Isolated Blocking & Level 1 Baseline (`10:15–11:15`, Member 1 + Member 2):**
   - **Member 1** finishes `blocking.py` (5 indexed passes with `a.split = b.split`) + `metrics.py` (full-split Pairwise P/R/F1 counting missed-blocking pairs as FN).
   - **Tune block caps on a `40k` Train slice** (never on Dev!) staying under pair budget (`<= 2.5M` train, `<= 300k` dev, `<= 800k` sealed test).
   - **Member 2** fits simple Level 1 baseline on `Train`, checks `Dev` once, and runs **Baseline once on `Sealed Test`** as the benchmark anchor.

---

### Phase 2 — Late Morning / Midday (`11:15–13:30`): Level 2 Pairwise ML, Clustering & Incremental Linking
1. **Vectorized Features & `GroupKFold` Calibration (`11:15–12:30`, Member 2):**
   - Build `features.py` (vectorized `rapidfuzz` + NumPy features, soft conflict penalties, `twin_risk_flag` — zero `household_id` or `true_entity_id`).
   - Run 5-fold `GroupKFold` on `Train` comparing LightGBM vs Logistic Regression; fit calibration + tune $\tau_{\text{merge}}$ on `40k`-density OOF Train slices.
2. **Greedy Average-Linkage Clustering + Runtime Guards (`12:30–13:15`, Member 2):**
   - Implement `clustering.py`: weakly connected components -> `max_comp_size = 150` fallback (`tau_cand += 0.10`) -> greedy average-linkage merge (missing = `0.0`, compound gender+name veto = $-\infty$, `max_cluster_size = 20`).
3. **Incremental Late-Batch Linker (`11:15–13:15`, Member 1 in parallel!):**
   - Build `incremental.py`: insert late batch -> query `source_records` blocking indexes -> score & merge/assign into existing `entities` in one ACID transaction. Verify on kickoff late-batch scenario.

---

### Phase 3 — Early Afternoon (`13:30–15:00` Stretch Stop): Level 3 API, Tests & Optional Stretch
1. **Untouched `Dev` Check & Error Analysis (`13:30–14:00`, Both):**
   - Run locked Level 2 pipeline on untouched `Dev (20k)` -> compute full-split Pairwise P/R/F1 vs Level 1 Baseline & vs naive connected components, run `error_analysis.py` (by source pair and field), populate `review_queue` (`review.py`).
2. **FastAPI + Single-Command `pytest` Suite (`13:30–14:30`, Member 1):**
   - `/health`, `/version` (commit SHA + model version), `/match`, `/review-queue`, `/review-queue/{id}/resolve`, OpenAPI `/docs`.
   - `pytest`: source adapters + 5th source, immutability trigger (`UPDATE`/`DELETE` fails), placeholder nulling, split-isolated blocking, features, clustering component-size guard & anti-chaining, incremental linking, FastAPI smoke tests.
3. **High-ROI Stretch Window (`14:30–15:00` — HARD STOP AT `15:00`!):**
   - *Only* if Core + tests pass before `14:30`, pick max 1–2:
     1. ACID `/entities/merge` & `/entities/unmerge` (`entity_link_history` + rollback test),
     2. SQL `WITH RECURSIVE` connected components vs NetworkX runtime benchmark.
   - **Stop all stretch work unconditionally at `15:00`.**

---

### Phase 4 — Rehearsal, Sealed Test & Hard Freeze (`15:00–18:00`)
1. **Mandatory Dev Dry-Run Rehearsal (`15:00–15:30`):**
   - Run the complete one-command fresh-clone pipeline (`README.md` -> data gen -> split -> DB/indexes -> match -> `predictions.csv` format & cluster-size validator) end-to-end on **`Dev`** so any packaging/path bug is caught 2.5 hours before freeze!
2. **Polish & Final Locked `Sealed Test` Run (`15:30–16:45`):**
   - Fix any dry-run rehearsal edge cases, verify zero secrets (`.env.example` clean), then run the frozen pipeline once on **`40k Sealed Test`** -> validate & commit `predictions.csv` (`record_id,entity_id`) + exact **Baseline -> Final Pairwise F1 lift**.
3. **Truthful Docs & Verification Gate (`16:45–17:50`):**
   - Finalize `README.md` (with per-member contributions), `DATA.md`, `AI_USAGE.md` (3 real AI bugs caught), and `docs/` (`architecture`, `data_model` with verified `EXPLAIN (ANALYZE, BUFFERS)` plans, `api`, `evaluation`, `runbook`, `limitations`) strictly matching actual code.
   - Run full `pytest` + API smoke test after final edit, and push `main` **strictly before `18:00`**.
