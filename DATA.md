# Data Documentation (`DATA.md`) — Track E Patient Record Matching

## 1. Source, Licence & Generation Method
- **Origin & Licence:** 100% synthetic dataset generated deterministically in-repo via [src/data/generate_data.py](src/data/generate_data.py) using `Faker==40.69.0`, `numpy==2.4.6`, and `pandas==3.1.2` (`--seed 42`). **Zero real patient data is used.** Internal hackathon synthetic data (reproducible under repo licence).
- **Frozen Generator & Splitter Commit SHA (Pre-Modeling Freeze):** `2851c9b8bb5554aec276361d8f739b2945269d4a`
- **Reproducibility Command:**
  ```bash
  python -m src.data.generate_data --n-records 200000 --seed 42
  python -m src.data.split_data --seed 42
  ```

---

## 2. Dataset Size & Split Integrity (Sorted LF CSV Checksums)

Sized explicitly to the Track E BYOD specification (**~200,000 total records**, **~20,000 dev**, **~40,000 sealed test**, and **~140,000 train/history**; noting this differs from the general draft overview PDF's 60k test count).

Splits are created **by `household_id`** (`split_data.py --seed 42`) so that:
1. All records of a patient entity **and** their twin/household lookalikes land in the exact same split (`train`, `dev`, or `sealed_test`), eliminating cross-split leakage of shared addresses/phones.
2. `record_id` values are randomly permuted (`rng.permutation`) before sorting CSVs by `record_id`, ensuring `record_id` numeric proximity leaks zero entity or household information.
3. All CSVs are sorted by `record_id` with Unix `\n` line endings for cross-OS SHA-256 verification:

| Artifact | Rows | Entities | Households | Twin Records | SHA-256 Checksum |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `train.csv` | 139,893 | 51,749 | 45,656 | 4,775 | `e872015e858a0635d29aeeb96db653374b17e2f412f1ce15e4ebae40a479f1dc` |
| `dev.csv` | 20,061 | 7,415 | 6,522 | 650 | `88bd7f40e67a63501e4b7e31b1f3dd31d6558d551e2d03629201a48eef59e183` |
| `sealed_test.csv` | 40,046 | 14,788 | 13,045 | 1,537 | `ddb6a672d4bf7b458395dc3e1d228a51b50b6113b55285c54df7b4a47d221bc4` |
| `ground_truth.csv` *(eval-only)* | 200,000 | 73,952 | 65,223 | 6,962 | `49886e32f2bd9531e713944453c342436222269408a440575b25242fe37062c8` |
| `dev_pairs.csv` *(diagnostic)* | 34,102 | — | — | — | `8d9a900eb5fb74c626b2df3a4c4d49474dc9ea1ea5964cc7ea8431f3bef874f9` |

- **Verified Disjointness:** `train`, `dev`, and `sealed_test` share **zero** `true_entity_id` and **zero** `household_id` values (asserted in `split_data.py` and `tests/test_phase0.py`).
- **Sealed Test Governance:** Model selection, probability calibration, blocking caps, and clustering threshold $\tau_{\text{merge}}$ are tuned exclusively on `train.csv` (`GroupKFold` + Train calibration slices). `dev.csv` is used strictly for clean milestone checks and error analysis; `sealed_test.csv` is held out until locked Baseline and Final runs.

---

## 3. Fields & Per-Source Formatting

### Observable Record Fields (`train.csv`, `dev.csv`, `sealed_test.csv`)
- `record_id`: Shuffled deterministic ID (`REC_0000001`..`REC_0200000`)
- `source_system`: Balanced across 4 sources — `pharmacy` (50,055), `clinic` (50,029), `lab` (49,959), `payer` (49,957)
- `record_date`: ISO `YYYY-MM-DD` encounter/claim date (`2024-01-01` + 0–699 days)
- `raw_name`: `clinic`/`pharmacy` (`First [M.] Last`), `lab` (`LAST, FIRST [M.]`), `payer` (optional `Mr./Ms./Dr.` prefix + `First [M.] Last`)
- `raw_dob`: `clinic` (`YYYY-MM-DD`), `lab` (`DD/MM/YYYY`), `pharmacy` (`MM-DD-YYYY`), `payer` (`YYYY/MM/DD`)
- `raw_gender`: `M`/`F`/`U` (`pharmacy` uses `Male`/`Female`/`Other`)
- `raw_phone`: `clinic` (`+1-XXX-XXX-XXXX`), `lab` (`XXXXXXXXXX`), `pharmacy` (`(XXX) XXX-XXXX`), `payer` (`XXX.XXX.XXXX`)
- `raw_address`: `<house_no> <street>, <city>, <state> <zip>` (with `lab` dropping address ~12% of the time)
- `raw_member_id`: Partial/masked formats — `clinic` (`****XXXXXX`), `lab` (`XX-XXXX-XXXX`), `pharmacy` (8-char suffix), `payer` (full or hyphenated 10-char ID)
- `split`: Split label (`train`, `dev`, `sealed_test`) used by Postgres to isolate blocking within splits

### Evaluation-Only Ground Truth (`ground_truth.csv`)
- `record_id`, `true_entity_id`, `household_id`, `is_twin`, `corruption_tags`, `split`. Never loaded into `source_records` or ML features.

---

## 4. Noise Profile, Non-Circular Design & Known Gaps
- **Observed Raw Missingness (across 200k):** `raw_name`: 0.00%, `raw_dob`: 1.60%, `raw_gender`: 1.80%, `raw_phone`: 5.78%, `raw_address`: 3.02%, `raw_member_id`: 7.36% (plus injected junk placeholder phones `0000000000`).
- **Clean Cross-Format Share:** 66.93% of records have zero field corruption beyond source formatting (1st record per entity is always clean anchor, plus ~35% of subsequent records).
- **Non-Circularity Guardrails:**
  - `generate_data.py` separates `SHARED_NICKNAMES` (12 pairs) from `GENERATOR_ONLY_NICKNAMES` (12 pairs omitted from matcher lookup tables) so the classifier cannot achieve inflated F1 by memorizing generator dictionaries.
  - Includes unmodeled error modes (`unmodeled_apt_drift`, `first_initial_only`, `surname_change`, `name_swap`, 1-char OCR typos, `DD↔MM` swaps, moved addresses, changed phones).
- **Known Gaps & Deliberate Choices:**
  1. **Deliberate Lookalike Stress Ratios:** ~2% of households are twins (`6,962` records, 3.48%) and ~9% are multi-person households sharing surname/address/phone—intentionally stressed above typical baseline clinic rates to evaluate hard-negative disambiguation.
  2. **Synthetic Demographics:** Uses `en_US` Faker names/addresses and uniform 50k counts per source rather than skewed regional/hospital volumes.
  3. **Kickoff Extensibility:** A 5th source (`telehealth`) and incremental late batch will be tested separately via `SourceAdapterRegistry` and `db/003_migrations.sql` without mutating this frozen 200k benchmark.
