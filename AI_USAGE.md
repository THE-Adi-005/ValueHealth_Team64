# AI Usage Log — Track E (Team 64)

## Tools & Agents Used
- **Antigravity (Gemini):** Architecture planning, schema/pipeline engineering, generator/splitter design, automated test authoring.
- **Verification Discipline:** Every generated schema, script, query plan, and ML step is verified directly via executed code, Postgres checks, and `pytest`.

---

## Concrete AI Mistakes Caught & Fixed

1. **AI Mistake #1 — Brittle Vetoes, Dev-Set Overloading & Missing Cross-Split DB Filter (`BUILD.md` Audit)**
   - **What was wrong:** Initial draft reused the 20k `dev` set for calibration, threshold $\tau$ tuning, and reporting; used standalone hard vetoes on house numbers / DOB distance / partial member IDs despite our own generator injecting moved addresses and DOB typos; and omitted `a.split = b.split` in Postgres blocking queries over the 200k table.
   - **How we caught it:** Audited the architecture against our data corruption assumptions and Postgres query semantics before building application modules.
   - **How we fixed it:** Added a `split` column + `a.split = b.split` across all blocking queries/indexes, isolated `Train` CV/calibration slices from untouched `Dev (20k)`, replaced standalone vetoes with learned soft-penalty features, and locked explicit greedy average-linkage clustering with component-size runtime guards.

2. **AI Mistake #2 — Infinite Loop in Small-Split Pair Sampling & Unhandled Postgres Savepoint (`split_data.py` & `test_phase0.py`)**
   - **What was wrong:** `build_diagnostic_dev_pairs()` looped `while len(neg_pairs) < 10_000:` without bounding by $\binom{N_{\text{dev}}}{2}$, causing an infinite hang on small test datasets (`n_records=400`, `n_dev≈40`, max pairs `780 < 10,000`). Separately, the DB trigger test caught a `RaiseException` without a nested `SAVEPOINT`, leaving the outer transaction aborted.
   - **How we caught it:** Ran `pytest tests/test_phase0.py`, observed `test_household_disjoint_split_and_determinism` stall at >16s, and traced the exact loop condition.
   - **How we fixed it:** Bounded `target_negatives = min(max_negatives, max_possible)` with vectorized index sampling and an explicit attempt cap, and wrapped trigger/constraint assertions in nested `with conn.transaction():` savepoints (`4 passed in 2.91s`).

3. **AI Mistake #3 — Sequential `record_id` Ordering Leaking Entity/Household Membership (`generate_data.py`)**
   - **What was wrong:** Initial generator assigned `REC_0000001, REC_0000002, ...` consecutively per patient entity, meaning `record_id` numeric proximity correlated directly with `true_entity_id` and `household_id`.
   - **How we caught it:** Audited generated CSV ID ordering prior to the 200k data freeze (`DATA.md`) to verify no unintended structural hints existed in observable columns.
   - **How we fixed it:** Added deterministic `rng.permutation(len(records))` shuffling of `record_id` before sorting output CSVs by `record_id`, breaking all correlation between `record_id` and latent entities/households.

4. **AI Mistake #4 — Cross-Fold OOF `NaN` Crash During 40k-Density Threshold Tuning (`model.py`)**
   - **What was wrong:** 5-fold `GroupKFold` wrote OOF scores only for pairs where both records lay in the same fold (`f1 == f2`), leaving cross-fold pairs as `np.nan`. Later combining folds `2+3` for the 40k threshold-tuning slice included cross-fold `(fold 2, fold 3)` pairs and crashed `PlattCalibrator.transform()` with `ValueError: Input X contains NaN`.
   - **How we caught it:** Observed the exact `sklearn` traceback when running `python -m src.matching.model train`.
   - **How we fixed it:** Trained an isolated holdout `tau_model` strictly on folds `0+1+2` (with `calibrator_tune` trained on fold `2` from `cal_model` on `0+1`) to score *all* pairs inside the ~40k `folds 3+4` slice cleanly with zero `NaN`s and zero leakage.

5. **AI Mistake #5 — `__main__.PlattCalibrator` Unpickle Failure Under FastAPI & Pytest (`model.py`)**
   - **What was wrong:** `PlattCalibrator` was defined inside `src/matching/model.py`, which was executed as `__main__` during `python -m src.matching.model train`. `joblib.dump` therefore serialized the class path as `__main__.PlattCalibrator`, crashing `joblib.load()` inside `uvicorn` and `pytest` with `AttributeError`.
   - **How we caught it:** Automated FastAPI smoke test (`tests/test_phase3.py`) hit `GET /version` and immediately caught the `AttributeError` on `PlattCalibrator`.
   - **How we fixed it:** Extracted `PlattCalibrator` into dedicated non-entrypoint module `src/matching/calibration.py` and retrained cleanly.

6. **AI Mistake #6 — Review Queue Flooded by Clear `p <= 0.01` Relatives & `p = 1.0` Matches (`review.py`)**
   - **What was wrong:** `classify_review_pairs()` flagged `COMPOUND_GENDER_CONTRADICTION` whenever `veto and full_token_set >= 0.55` and flagged `POSSIBLE_TWIN_SAME_ADDR_DOB` whenever `twin_flag and p >= 0.25`. That queued `4,709` obvious household rejections (`max_p = 0.0103`) and `p = 1.0000` confident nickname matches.
   - **How we caught it:** Queried `review_queue` min/max scores by `reason_code` directly in PostgreSQL after the first `dev` run.
   - **How we fixed it:** Bounded `POSSIBLE_TWIN_SAME_ADDR_DOB` to `[0.20, 0.85]` and `COMPOUND_GENDER_CONTRADICTION` to `veto and p >= 0.20` so reviewers see only genuinely contested pairs.
