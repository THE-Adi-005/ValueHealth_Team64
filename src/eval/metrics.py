"""End-to-end entity resolution evaluation metrics (blocking recall and contingency-table Pairwise F1)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd


def compute_true_pairs(truth_df: pd.DataFrame, split: str | None = None) -> set[tuple[str, str]]:
    """Return all unordered true same-entity record pairs (r1 < r2) in a split."""
    df = truth_df if split is None else truth_df[truth_df["split"] == split]
    true_pairs: set[tuple[str, str]] = set()
    for _, grp in df.groupby("true_entity_id", sort=False):
        if len(grp) < 2:
            continue
        rids = sorted(grp["record_id"].tolist())
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                true_pairs.add((rids[i], rids[j]))
    return true_pairs


def evaluate_blocking(
    candidate_pairs: Iterable[tuple[str, str]],
    truth_df: pd.DataFrame,
    split: str,
) -> dict[str, float | int]:
    """Measure candidate pair count, candidate precision, and blocking recall vs ALL true pairs."""
    cand_set = {(a, b) if a < b else (b, a) for a, b in candidate_pairs if a != b}
    true_set = compute_true_pairs(truth_df, split=split)
    tp = len(cand_set & true_set)
    n_cand = len(cand_set)
    n_true = len(true_set)
    recall = (tp / n_true) if n_true > 0 else 1.0
    precision = (tp / n_cand) if n_cand > 0 else 0.0
    return {
        "split": split,
        "candidate_pairs": n_cand,
        "true_pairs": n_true,
        "blocked_true_pairs": tp,
        "missed_true_pairs": n_true - tp,
        "blocking_recall": round(recall, 6),
        "candidate_precision": round(precision, 6),
    }


def evaluate_clustering(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    split: str,
) -> dict[str, float | int]:
    """Compute exact end-to-end Pairwise Precision, Recall, and F1 over ALL records in split.

    Missed pairs not retrieved by blocking are automatically included in the FN denominator.
    Uses O(N) contingency-table combinatorics over (pred_entity_id, true_entity_id).
    """
    gt_split = truth_df[truth_df["split"] == split][["record_id", "true_entity_id"]].copy()
    merged = gt_split.merge(pred_df[["record_id", "entity_id"]], on="record_id", how="left")

    missing_preds = int(merged["entity_id"].isna().sum())
    if missing_preds > 0:
        raise ValueError(f"Missing predicted entity_id for {missing_preds} records in split={split}")

    # Total predicted pairs = sum_c C(|C|, 2)
    pred_sizes = merged.groupby("entity_id").size().to_numpy()
    pred_pairs = int(np.sum(pred_sizes * (pred_sizes - 1) // 2))

    # Total true pairs = sum_e C(|E|, 2)
    true_sizes = merged.groupby("true_entity_id").size().to_numpy()
    true_pairs = int(np.sum(true_sizes * (true_sizes - 1) // 2))

    # True positives = sum_{c, e} C(k_{ce}, 2)
    cell_counts = merged.groupby(["entity_id", "true_entity_id"]).size().to_numpy()
    tp = int(np.sum(cell_counts * (cell_counts - 1) // 2))

    fp = pred_pairs - tp
    fn = true_pairs - tp

    precision = (tp / pred_pairs) if pred_pairs > 0 else 0.0
    recall = (tp / true_pairs) if true_pairs > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "split": split,
        "n_records": int(len(merged)),
        "pred_entities": int(len(pred_sizes)),
        "true_entities": int(len(true_sizes)),
        "max_pred_cluster_size": int(pred_sizes.max()) if len(pred_sizes) else 0,
        "singleton_rate": round(float(np.mean(pred_sizes == 1)), 4) if len(pred_sizes) else 0.0,
        "tp_pairs": tp,
        "fp_pairs": fp,
        "fn_pairs": fn,
        "pairwise_precision": round(precision, 6),
        "pairwise_recall": round(recall, 6),
        "pairwise_f1": round(f1, 6),
    }


def cluster_assignments_to_df(record_ids: Iterable[str], labels: dict[str, str]) -> pd.DataFrame:
    """Convert mapping record_id -> entity_id into sorted DataFrame matching predictions format."""
    rows = [{"record_id": rid, "entity_id": labels[rid]} for rid in sorted(record_ids)]
    return pd.DataFrame(rows, columns=["record_id", "entity_id"])
