# Track E: Complete Living Project Guide (`PROJECT_GUIDE.md`)

> **Last Updated:** Phase 4 Complete — Final `40k` Sealed Test Verified (`Pairwise F1 = 0.996772`, `+0.0736` over `0.923196` baseline), All Docs & Tests Complete
> **Governing Prompt:** [context.txt](file:///f:/ValueHealthAI/context.txt) | **Execution Plan:** [BUILD.md](file:///f:/ValueHealthAI/BUILD.md) | **Data Freeze:** [DATA.md](file:///f:/ValueHealthAI/DATA.md)

---

## 1. Complete Picture: What We Have Done Till Now (Verified)

### Phase 0 — Infra, Frozen 200k BYOD Data & Household Split (DONE)
- **Git & Python `3.11.9` Setup:** Initialized `main` branch, pinned 43 packages in [requirements.txt](file:///f:/ValueHealthAI/requirements.txt) (UTF-8 without BOM), created [.env.example](file:///f:/ValueHealthAI/.env.example) (ports `5433` / `8008` to avoid colliding with local services on `5432`/`8000`/`8080`), [docker-compose.yml](file:///f:/ValueHealthAI/docker-compose.yml), and [Dockerfile](file:///f:/ValueHealthAI/Dockerfile).
- **PostgreSQL 16 + Immutable Schema ([db/001_schema.sql](file:///f:/ValueHealthAI/db/001_schema.sql)):** Running `valuehealth_team64_db` (`postgres:16-alpine`) with `pg_trgm 1.6`, 4 lean tables (`source_records`, `entities`, `record_entity_links`, `review_queue`), `split` isolation, `UNIQUE(record_id)` 1-to-1 link constraint, `CHECK` constraints, and `trg_source_records_immutable` blocking `UPDATE`/`DELETE`.
- **Two-Commit Data Freeze (`2851c9b` -> `a77815b`):**
  - Generated **200,000** records across **73,952** latent entities & **65,223** households (`6,962` twin records = `3.48%`, balanced across `pharmacy` `50,055`, `clinic` `50,029`, `lab` `49,959`, `payer` `49,957`) via [src/data/generate_data.py](file:///f:/ValueHealthAI/src/data/generate_data.py).
  - Split by `household_id` (`--seed 42`) via [src/data/split_data.py](file:///f:/ValueHealthAI/src/data/split_data.py) into sorted LF CSVs: `train.csv` (**139,893**), `dev.csv` (**20,061**), `sealed_test.csv` (**40,046**), evaluation-only `ground_truth.csv` (**200,000**), and diagnostic `dev_pairs.csv` (**34,102**).
  - Froze generator Commit 1 SHA (`2851c9b8bb5554aec276361d8f739b2945269d4a`) and all sorted-CSV SHA-256 checksums inside [DATA.md](file:///f:/ValueHealthAI/DATA.md).
- **Logged Real Caught AI Bugs ([AI_USAGE.md](file:///f:/ValueHealthAI/AI_USAGE.md)):** Documented 3 real catches: architecture audit fixes, small-split infinite loop in `dev_pairs`, and `record_id` permutation to eliminate sequential entity leakage.

### Phase 1A — 200k Ingestion & BEFORE/AFTER Query-Plan Proof (DONE)
- **Bulk Load ([src/ingestion/ingest_splits.py](file:///f:/ValueHealthAI/src/ingestion/ingest_splits.py), [src/ingestion/loader.py](file:///f:/ValueHealthAI/src/ingestion/loader.py)):** Normalized and loaded all `200,000` rows (`train=139,893`, `dev=20,061`, `sealed_test=40,046`) via temp-table `COPY ... INCLUDING DEFAULTS` + `ON CONFLICT DO NOTHING`.
- **Observed `EXPLAIN (ANALYZE, BUFFERS)` Speedups ([docs/plans_before.txt](file:///f:/ValueHealthAI/docs/plans_before.txt) vs [docs/plans_after.txt](file:///f:/ValueHealthAI/docs/plans_after.txt)):**
  - Pass 1 (`dmeta_last + birth_year`): **`58.178 ms`** (`Parallel Seq Scan`) -> **`0.092 ms`** (`Index Scan`, **632× faster**)
  - Pass 2 (`dob_norm + dmeta_first`): **`37.713 ms`** (`Parallel Seq Scan`) -> **`0.088 ms`** (`Index Scan`, **428× faster**)
  - Pass 3 (`phone_norm`): **`37.303 ms`** (`Parallel Seq Scan`) -> **`0.133 ms`** (`Index Scan`, **280× faster**)
  - Pass 5 (`pg_trgm % + <->` Top-25): **`242.922 ms`** (`Parallel Seq Scan`) -> **`6.104 ms`** (`Bitmap Index Scan`, **40× faster**)
- **Zero Unused Indexes Verified (`pg_stat_user_indexes`):** Every blocking index shows active scans after running blocking (`idx_sr_split_dmeta_last_byear: 154,159`, `idx_sr_split_phone: 112,202`, `idx_sr_split_postal_dmeta_last: 109,493`, `idx_sr_split_dob_dmeta_first: 108,555`, `idx_sr_split_member_id: 14,259`, `idx_sr_full_name_trgm: 5`).

### Phase 1B — Split-Isolated Blocking, Metrics & Level 1 Baseline (DONE)
- **Observed Level 1 Baseline Benchmarks Across All 3 Splits:**
  - **`train_40k_slice` (40,001 rows, [docs/baseline_train40k.json](file:///f:/ValueHealthAI/docs/baseline_train40k.json)):** `5.955s` | `89,113` pairs | **Blocking Recall `0.9889`** | **`Pairwise F1 = 0.924515`** (`P=0.9659`, `R=0.8865`, `1,503` FP, `5,459` FN)
  - **`dev` (20,061 rows, [docs/baseline_dev.json](file:///f:/ValueHealthAI/docs/baseline_dev.json)):** `1.626s` | `37,450` pairs | **Blocking Recall `0.9890`** | **`Pairwise F1 = 0.926631`** (`P=0.9670`, `R=0.8895`, `732` FP, `2,663` FN)
  - **`sealed_test` Anchor (40,046 rows, [docs/baseline_sealed.json](file:///f:/ValueHealthAI/docs/baseline_sealed.json)):** `3.719s` | `89,941` pairs | **Blocking Recall `0.9881`** | **`Pairwise F1 = 0.923196`** (`P=0.9575`, `R=0.8912`, `1,904` FP, `5,239` FN)

### Phase 3 & Phase 4 — API, Error Analysis, Stretch Benchmark & Final Sealed Test (DONE)
- **Tests:** **`14 passed in 8.12s`** ([tests/test_phase3.py](file:///f:/ValueHealthAI/tests/test_phase3.py) & [tests/test_kickoff_twist.py](file:///f:/ValueHealthAI/tests/test_kickoff_twist.py) verifying FastAPI `/health`, `/version`, `/match` valid + 422, ACID `/entities/merge` & `/unmerge`, and live 5th-source `telehealth` late-batch linking).
- **Refined Review Queue ([src/matching/review.py](file:///f:/ValueHealthAI/src/matching/review.py)):** Flagged **`21`** contested pairs on `dev` (`11` possible twins, `9` borderline soft conflicts, `1` borderline match) and **`48`** on `sealed_test` (`30` possible twins, `11` borderline soft conflicts, `7` borderline matches).
- **Stretch Benchmark ([docs/graph_benchmark.json](file:///f:/ValueHealthAI/docs/graph_benchmark.json)):** SQL `WITH RECURSIVE` connected components (`0.0345s`) matched `NetworkX` (`0.0060s`) identically (`1,776` components on `2,000` nodes).
- **Clean `dev` Rehearsal ([docs/final_dev_metrics.json](file:///f:/ValueHealthAI/docs/final_dev_metrics.json)):** `Pairwise F1 = 0.997025` (`Precision = 1.0000`, `0` FP, `143` FN, `max_cluster_size = 6` vs Baseline `0.926631` and Naive CC `39` FP).
- **Final `40k` Sealed Test ([docs/final_sealed_test_metrics.json](file:///f:/ValueHealthAI/docs/final_sealed_test_metrics.json), [predictions.csv](file:///f:/ValueHealthAI/predictions.csv)):**
  - Baseline `0.923196` (`1,904` FP / `5,239` FN) -> **Final `0.996772`** (`Precision = 0.999791`, `Recall = 0.993772`, **`10` FP** [100% twins], **`300` FN**, `max_cluster_size = 6`; Naive CC leaked `222` FP with `max_cluster_size = 9`).
  - `predictions.csv` validated (`40,046` rows, `14,888` unique entities, zero nulls).

---

## 2. Complete Checklist & Interview Prep Focus

| Artifact / Criterion | Status | Where to Verify |
| :--- | :--- | :--- |
| **35% Sealed-Test Lift & Split Soundness** | DONE | [predictions.csv](file:///f:/ValueHealthAI/predictions.csv), [DATA.md](file:///f:/ValueHealthAI/DATA.md), [docs/evaluation.md](file:///f:/ValueHealthAI/docs/evaluation.md) |
| **25% Approach, BYOD Data & DB Reasoning** | DONE | [docs/architecture.md](file:///f:/ValueHealthAI/docs/architecture.md), [docs/data_model.md](file:///f:/ValueHealthAI/docs/data_model.md), [db/001_schema.sql](file:///f:/ValueHealthAI/db/001_schema.sql) |
| **20% Eval, Error Analysis & Query Plans** | DONE | [docs/dev_error_analysis.json](file:///f:/ValueHealthAI/docs/dev_error_analysis.json), [docs/sealed_test_error_analysis.json](file:///f:/ValueHealthAI/docs/sealed_test_error_analysis.json), [docs/plans_before.txt](file:///f:/ValueHealthAI/docs/plans_before.txt), [docs/plans_after.txt](file:///f:/ValueHealthAI/docs/plans_after.txt) |
| **20% Code Quality, Tests & Docs** | DONE | [README.md](file:///f:/ValueHealthAI/README.md), [docs/api.md](file:///f:/ValueHealthAI/docs/api.md), [docs/runbook.md](file:///f:/ValueHealthAI/docs/runbook.md), [docs/limitations.md](file:///f:/ValueHealthAI/docs/limitations.md), [AI_USAGE.md](file:///f:/ValueHealthAI/AI_USAGE.md) |

---

## 3. Which Tools We Used (And *Why* Each One)

| Tool / Library (Pinned Version) | Role in System | Why Chosen Over Alternatives |
| :--- | :--- | :--- |
| **Python `3.11.9` & `python:3.11-slim`** | Core runtime & Docker container | Mature prebuilt binary wheels on Windows & Linux (`cp311-win_amd64`), avoiding Python 3.13 wheel risk. |
| **PostgreSQL `16-alpine` + `pg_trgm 1.6`** | Relational data layer & blocking engine | Enforces `UNIQUE`, `CHECK`, triggers (`BEFORE UPDATE OR DELETE`), composite partial B-tree indexes, and trigram GIN similarity. |
| **`psycopg 3.3.10` + `SQLAlchemy 2.1.10`** | Database driver & bulk `COPY` | Native `COPY ... FROM STDIN` loads 200k rows in seconds safely with parameterized SQL (`%s`). |
| **`Faker 40.69.0` + `numpy 2.4.6` + `pandas 3.1.2`** | BYOD generator & CSV splits | Pool-cached `Faker` + vectorized `numpy` builds 200k realistic records in seconds; LF `\n` sorted CSVs give deterministic SHA-256s. |
| **`jellyfish 1.3.0` (`metaphone`)** | Phonetic encoding | Fast C-backed phonetic keys (`Katherine` & `Catherine` -> `K0RN`) materialized once at ingestion for fast SQL B-tree indexing. |
| **`RapidFuzz 3.14.7`** | Fuzzy string similarity | C++ SIMD-accelerated Jaro-Winkler, token-sort, and token-set ratios (`~10–50x` faster than pure Python / `difflib`). |
| **`lightgbm 4.7.0` + `scikit-learn 1.9.1`** | Pairwise classifier & calibration | Handles non-linear interactions (`twin_risk_flag`, missingness + conflict signals) fast; `GroupKFold` prevents entity leakage. |
| **`networkx 3.6.1`** | Graph component partitioning | Extracts weakly connected components in linear time before running bounded greedy average-linkage clustering. |
| **`FastAPI 0.168.0` + `Uvicorn 0.57.0` + `Pydantic 2.14.4`** | Serving API & OpenAPI | Auto-generates OpenAPI `/docs`, validates dirty payloads cleanly (HTTP 422 instead of 500), serves `/health`, `/version`, `/match`. |
| **`pytest 9.2.0` + `httpx 0.29.0`** | Automated test suite | Verifies DB triggers, constraints, blocking isolation, clustering guards, and API endpoints in one command. |

---

## 4. How It Works & Edge Cases With Concrete Examples

### Layer A — BYOD Data Generation & Split Hygiene (`src/data/`)

| Edge Case | Concrete Example | Why It Breaks Naive Pipelines | How We Tackle It |
| :--- | :--- | :--- | :--- |
| **1. Sequential `record_id` leak** | `REC_0000001`, `REC_0000002`, `REC_0000003` all belong to `ENT_0000001`. | Numeric ID order leaks cluster identity even if excluded from ML. | Permute `record_id` deterministically (`rng.permutation`) before sorting CSVs. |
| **2. Household leakage across splits** | Twin A (`REC_10`) in `train` and Twin B (`REC_11`) in `dev` share `10 Oak St` & phone `5551234567`. | Model memorizes shared household address/phone in training and cheats on `dev`/`test`. | Split by **`household_id`** (`split_data.py`), keeping whole families/twins together inside one split. |
| **3. Circular nickname/typo cheating** | Generator corrupts `"William"` -> `"Bill"` and matcher only looks up the exact same dictionary. | Dev F1 looks artificially near-perfect without generalizing. | Keep `GENERATOR_ONLY_NICKNAMES` (`Margaret`↔`Peggy`, `Charles`↔`Chuck`) out of matcher lookups + add `unmodeled_apt_drift`. |
| **4. Windows vs Linux SHA mismatch** | Windows writes `\r\n` CSVs; Linux Docker writes `\n`. | Checksums in `DATA.md` fail verification across OSes. | Force `lineterminator="\n"` and sort every split CSV by `record_id`. |
| **5. Small-split sampling hang** | Sampling `10,000` random negatives when `n_dev = 40` ($\max = 780$ pairs). | Infinite `while` loop freezes tests. | Bound `target_negatives = min(max_negatives, max_possible)` with attempt cap. |

### Layer B — Ingestion, Normalization & PostgreSQL (`src/ingestion/`, `db/`)

| Edge Case | Concrete Example | Why It Breaks Naive Pipelines | How We Tackle It |
| :--- | :--- | :--- | :--- |
| **6. Junk placeholders exploding blocks** | 4,000 unrelated patients all have phone `"0000000000"` or DOB `"1900-01-01"` or name `"UNKNOWN"`. | Blocking puts all 4,000 into one block -> $\binom{4000}{2} \approx 8\text{M}$ junk pairs! | Null out `PLACEHOLDER_STRINGS`, `PLACEHOLDER_PHONES`, and `PLACEHOLDER_DOBS` in `normalize.py` before DB insert. |
| **7. Heterogeneous source formats** | `lab`: `"SMITH, JONATHAN A."`, `12/04/1985` vs `clinic`: `"Jonathan Smith"`, `1985-04-12`. | Exact comparison fails on every cross-source record. | `SourceAdapterRegistry` flags `name_is_last_first` & per-source `date_formats`; `normalize_name` handles `"Last, First"` commas & honorifics (`Dr.`, `Jr.`). |
| **8. Partial / masked member IDs** | `clinic`: `"****345678"`, `lab`: `"AB-XXXX-5678"`, `payer`: `"AB12345678"`. | Raw strings look totally unrelated (`0.2` edit similarity). | Strip `*` and `XXX+` masks (`normalize_member_id`); Pass 5 blocks on `(last4_member_id, birth_year)` and features compute suffix overlap. |
| **9. Single-letter first initial blocks** | `"J Smith"` -> `metaphone("j") = "J"`. | Matches everyone whose name starts with `J`. | Require `len(token) >= 2` for `dmeta_first` / `dmeta_last` while keeping `first_name_norm = "j"` for feature scoring. |
| **10. `pg_trgm` GIN silently doing Seq Scan** | Using `similarity(a, b) > 0.45` or parameterized `SET LOCAL ... = %s`. | Postgres ignores GIN for `similarity() > x` and errors on parameterized `SET LOCAL`. | Use `SELECT set_config('pg_trgm.similarity_threshold', %s, true);` + `%` operator + `<->` top-25 limit. |
| **11. `COPY` temp-table losing defaults** | `CREATE TEMP TABLE _stg (LIKE source_records)` drops `DEFAULT NOW()` on `ingested_at`. | `NotNullViolation` crash during `COPY`. | Use `(LIKE source_records INCLUDING DEFAULTS)`. |
| **12. Cross-split DB pairs & mutability** | Joining `train` row to `sealed_test` row or accidental `UPDATE source_records`. | Contaminates block sizes and breaks immutability promise. | `split` column + `a.split = b.split` in every blocking query + `BEFORE UPDATE OR DELETE` trigger on `source_records`. |

### Layer C — Blocking, Features, Clustering & Serving (`src/matching/`, `src/api/`)

| Edge Case | Concrete Example | Why It Breaks Naive Pipelines | How We Tackle It |
| :--- | :--- | :--- | :--- |
| **13. Common surname block overflow** | `(SM0, 1980)` (`Smith, 1980`) has 300 records in `140k` train (`> cap = 139`). | Either explodes pairs (`44,850`) or drops all `"John Smith"` matches if skipped. | `blocking.py` Pass 1 **refines** overflow keys by adding `LEFT(first_name_norm, 1)` (`"J Smith 1980"`). |
| **14. Twins & family lookalikes vs real moves** | Twins `"John Smith"` & `"Jason Smith"`, same DOB/address/phone **vs** `"John Smith"` who moved from `10 Oak St` to `45 Pine Rd`. | Hard-vetoing distinct house numbers kills true moved patients; ignoring twin cues merges twins. | Keep `house_number_conflict`, `dob_conflict`, and `member_id_conflict` as **learned soft penalties** + `twin_risk_flag`; reserve hard veto only for compound contradictions (`M` vs `F` gender + `first_jw < 0.70` + no exact member ID). |
| **15. Swapped `DD ↔ MM` & maiden names** | `04/12/1985` vs `12/04/1985`, or `"Sarah Miller"` -> `"Sarah Davis"`. | Exact DOB & surname blocking both miss. | Pass 2 (`dob + dmeta_first`) catches surname changes; Pass 5 `dob_swap_buckets` catches `DD↔MM` swaps; features compute explicit `dob_day_month_swapped` & `name_swapped_match`. |
| **16. Transitive chaining collapse** | $(A,B)=0.92$, $(C,D)=0.90$, weak noisy bridge $(B,C)=0.51$. | Naive connected components merges $\{A,B,C,D\}$ creating 4 false pairs! | **Greedy Average-Linkage Clustering** within connected components evaluates mean cross-cluster score (treating unblocked pairs as `0.0`); $\bar{p}(\{A,B\},\{C,D\}) \approx 0.13 < \tau_{\text{merge}}$ blocks the collapse! |
| **17. Runaway giant component runtime** | Rare dense cluster component of 600 records ($600^2$ linkage iterations). | Stalls clustering near `18:00` freeze. | `max_comp_size = 150` guard bumps `tau_cand` (`+0.10`) locally to fracture mega-components before average-linkage, plus `max_cluster_size = 20`. |
| **18. Optimism bias in evaluation** | Measuring F1 only on blocked pairs or `dev_pairs.csv`. | Ignores pairs missed by blocking and real false-positive blocker distribution. | `evaluate_clustering()` in `metrics.py` uses full-split $O(N)$ contingency tables so every missed-blocking pair counts in `FN`. |

---

## 5. Final Verification & Remaining Hackathon-Day Checklist

- **Live UI & OpenAPI:** Open **`http://localhost:8008/`** (interactive matcher UI) or **`http://localhost:8008/docs`** (OpenAPI). *(Note: on Windows Chrome, never browse to `0.0.0.0:8008` — `0.0.0.0` is a server bind address and fails with `ERR_ADDRESS_INVALID`.)*
- **Remaining Hackathon-Day Items Before `18:00` Freeze:**
  1. **Second teammate commits:** Have your teammate clone `https://github.com/THE-Adi-005/ValueHealth_Team64` and push real commits from their own GitHub account.
  2. **Starter repo & `09:00` kickoff twists:** If ValueHealth provides a starter template repository (`patient-record-linkage`) or announces a `09:00` requirement change (5th source + late batch + DB change), register it in `src/ingestion/adapters.py`, add migration SQL in `db/003_migrations.sql`, and verify `predictions.csv` matches the exact required template path/format.
  3. **Fresh-clone rehearsal:** Verify `--mode full` on a clean DB or fresh clone per `README.md`.
