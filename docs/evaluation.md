# Evaluation & Error Analysis — Track E Patient Record Matching

All Pairwise Precision, Recall, and F1 numbers below are computed **end-to-end across all true pairs in the split** via $O(N)$ contingency tables ([src/eval/metrics.py](file:///f:/ValueHealthAI/src/eval/metrics.py)), meaning true pairs missed by blocking are automatically penalized as False Negatives.

---

## 1. Train-Only 5-Fold `GroupKFold` Model Comparison
*(Evaluated strictly within `train.csv` (`139,893` rows, `570,696` candidate pairs, `29.13%` positive rate), grouped by `household_id`; [docs/train_cv_comparison.json](file:///f:/ValueHealthAI/docs/train_cv_comparison.json).)*

| Model | OOF ROC-AUC | OOF Avg Precision | OOF LogLoss |
| :--- | ---: | ---: | ---: |
| **LightGBM (`LGBMClassifier`)** | **0.999998** | **0.999998** | **0.001717** |
| Logistic Regression (`Pipeline`) | 0.999989 | 0.999992 | 0.003645 |

- **Top Learned Features (LightGBM split count):** `name_swapped_score` (772), `first_jw` (618), `num_matching_fields` (500), `full_token_set` (469), `full_token_sort` (395), `last_jw` (393), `phone_sim` (373), `full_jw` (340), `member_id_conflict` (312).
- **40k-Density OOF Threshold Tuning (`folds 3+4`, `40,000` rows):** Tuned $\tau_{\text{merge}} = 0.35$ (Greedy Average-Linkage `F1 = 0.996491`, `FP = 10`, `FN = 325` vs Naive CC `F1 = 0.996373`, `FP = 121`, `FN = 226`).

---

## 2. Baseline vs Final Results (`Dev` & `Sealed Test`)

| Split & Method | Blocking Recall | Pairwise Precision | Pairwise Recall | Pairwise F1 | FP (False Merges) | FN (Missed Links) | Max Cluster Size |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dev (`20,061`) — Level 1 Baseline** | 0.9890 | 0.9670 | 0.8895 | **0.926631** | 732 | 2,663 | 11 |
| **Dev (`20,061`) — Level 2 + Naive CC** | 0.9890 | 0.9984 | 0.9960 | 0.997175 | 39 | 97 | 8 |
| **Dev (`20,061`) — Final (Greedy Avg-Linkage)** | 0.9890 | **1.0000** | 0.9941 | **0.997025** | **0** | 143 | **6** |
| **Sealed Test (`40,046`) — Level 1 Baseline** | 0.9881 | 0.9575 | 0.8912 | **0.923196** | 1,904 | 5,239 | 11 |
| **Sealed Test (`40,046`) — Level 2 + Naive CC** | 0.9881 | 0.9954 | 0.9954 | 0.995402 | 222 | 221 | 9 |
| **Sealed Test (`40,046`) — Final (Greedy Avg-Linkage)** | 0.9881 | **0.9998** | **0.9938** | **0.996772** | **10** | **300** | **6** |

- **Sealed Test Lift Over Baseline:** **`+0.0736` Pairwise F1** (`0.923196 -> 0.996772`), cutting False Merges by **99.5%** (`1,904 -> 10`) and Missed Links by **94.3%** (`5,239 -> 300`).
- **Why Anti-Chaining Matters at 40k Scale:** On `dev` (`20k`), Naive CC leaked `39` false merges (`max_cluster_size = 8` vs true max `6`); when density doubled to `40k` on `sealed_test`, Naive CC false merges jumped to **`222`** (`max_cluster_size = 9`), whereas Greedy Average-Linkage capped `max_cluster_size = 6` and held false merges to **`10`** (`22×` reduction, higher overall F1 `0.996772` vs `0.995402`).

---

## 3. Error Analysis (False Merges & Missed Links)

### `dev` (`0` False Merges, `143` Missed Links — [docs/dev_error_analysis.json](file:///f:/ValueHealthAI/docs/dev_error_analysis.json))
- **Pipeline Stage of Missed Links:** `128 / 143` (`89.5%`) were `missed_by_blocking`; only `15` were `blocked_then_rejected_by_model_or_clustering`.
- **By Source Pair (FN):** Uniform across cross-source pairs (`lab <-> pharmacy`: 28, `lab <-> payer`: 26, `payer <-> pharmacy`: 25, `clinic <-> pharmacy`: 21, `clinic <-> payer`: 20, `clinic <-> lab`: 20).
- **Top Corruptions on Missed Links:** `missing_phone` (83), `dob_typo` (74), `old_or_moved_address` (69), `missing_dob` (65), `surname_change` (63), `changed_phone` (56), `missing_member_id` (44) — multi-field compound drift where no single blocking key survived intact.

### `sealed_test` (`10` False Merges, `300` Missed Links — [docs/sealed_test_error_analysis.json](file:///f:/ValueHealthAI/docs/sealed_test_error_analysis.json))
- **False Merges (`10` total):** **100% (`10 / 10`) were `twin_collision`** (same surname, exact DOB, shared address/phone, zero unrelated or non-twin family collisions!).
- **Missed Links (`300` total):** `273` `missed_by_blocking` vs `27` rejected by model/clustering; top drivers: `missing_phone` (165), `surname_change` (160), `dob_typo` (149), `missing_member_id` (131), `changed_phone` (124), `missing_dob` (121), `old_or_moved_address` (115), `name_swap` (95).
- **Human Review Queue Routing:** Flagged **`21`** contested pairs on `dev` (`11` possible twins, `9` borderline soft conflicts, `1` borderline match) and **`48`** on `sealed_test` (`30` possible twins, `11` borderline soft conflicts, `7` borderline matches).

---

## 4. Stretch Benchmark: SQL `WITH RECURSIVE` vs NetworkX
On a 2,000-node subgraph of `dev` (`236` edges above $\tau_{\text{merge}} = 0.35$, [docs/graph_benchmark.json](file:///f:/ValueHealthAI/docs/graph_benchmark.json)):
- **Exact Component Parity:** Both returned **`1,776`** connected components (`counts_match = true`).
- **Latency:** In-memory NetworkX **`0.0060s`** vs PostgreSQL `WITH RECURSIVE` **`0.0345s`**. We compute components in Python/NetworkX for speed and run Greedy Average-Linkage inside each bounded component to eliminate chaining.
