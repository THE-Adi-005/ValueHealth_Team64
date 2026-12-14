"""Level 1 Baseline: Split-isolated blocking audit + simple normalized rule scorer + connected components."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import psycopg

from src.eval.metrics import cluster_assignments_to_df, evaluate_blocking, evaluate_clustering
from src.ingestion.loader import get_psycopg_dsn
from src.matching.blocking import generate_candidate_pairs_for_split


def fetch_split_records(conn: psycopg.Connection[Any], split: str) -> dict[str, dict[str, Any]]:
    """Fetch normalized fields for a single split from Postgres (excluding any ground truth)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT record_id, first_name_norm, last_name_norm, dob_norm,
                   gender_norm, phone_norm, postal_code, member_id_norm
            FROM source_records
            WHERE split = %s;
            """,
            (split,),
        )
        rows = cur.fetchall()
    return {
        r[0]: {
            "first": r[1],
            "last": r[2],
            "dob": r[3],
            "gender": r[4],
            "phone": r[5],
            "postal": r[6],
            "member_id": r[7],
        }
        for r in rows
    }


def score_baseline_pairs(
    pairs: list[tuple[str, str]],
    rec_map: dict[str, dict[str, Any]],
) -> list[float]:
    """Simple Level 1 deterministic exact-match baseline score in [0.0, 1.0]."""
    scores: list[float] = []
    for r1, r2 in pairs:
        a = rec_map[r1]
        b = rec_map[r2]
        s = 0.0
        if a["first"] and b["first"] and a["first"] == b["first"]:
            s += 0.25
        if a["last"] and b["last"] and a["last"] == b["last"]:
            s += 0.25
        if a["dob"] and b["dob"] and a["dob"] == b["dob"]:
            s += 0.25
        if a["phone"] and b["phone"] and a["phone"] == b["phone"]:
            s += 0.15
        if a["member_id"] and b["member_id"] and a["member_id"] == b["member_id"]:
            s += 0.15
        if a["postal"] and b["postal"] and a["postal"] == b["postal"]:
            s += 0.10
        scores.append(min(1.0, s))
    return scores


def cluster_connected_components(
    record_ids: list[str],
    pairs: list[tuple[str, str]],
    scores: list[float],
    threshold: float,
    prefix: str = "BASE_ENT",
) -> dict[str, str]:
    """Group edges >= threshold using naive connected components (Level 1 baseline)."""
    g = nx.Graph()
    g.add_nodes_from(record_ids)
    for (r1, r2), sc in zip(pairs, scores):
        if sc >= threshold:
            g.add_edge(r1, r2)

    labels: dict[str, str] = {}
    for idx, comp in enumerate(sorted((sorted(c) for c in nx.connected_components(g)), key=lambda c: c[0]), start=1):
        eid = f"{prefix}_{idx:07d}"
        for rid in comp:
            labels[rid] = eid
    return labels


def select_train_slice_ids(truth_df: pd.DataFrame, target_records: int = 40_000, seed: int = 42) -> set[str]:
    """Sample a 40k-density household-intact slice from train for blocking/threshold tuning."""
    train_gt = truth_df[truth_df["split"] == "train"]
    hh_sizes = train_gt.groupby("household_id").size()
    rng = np.random.default_rng(seed)
    hhs = np.array(sorted(hh_sizes.index.tolist()))
    rng.shuffle(hhs)

    chosen_hhs: list[str] = []
    running = 0
    for hh in hhs:
        chosen_hhs.append(str(hh))
        running += int(hh_sizes[hh])
        if running >= target_records:
            break
    return set(train_gt.loc[train_gt["household_id"].isin(chosen_hhs), "record_id"].tolist())


def run_level1_baseline(
    split: str,
    truth_path: Path = Path("data/generated/splits/ground_truth.csv"),
    threshold: float = 0.55,
    tune_train_slice: bool = False,
    max_pair_budget: int | None = None,
) -> dict[str, Any]:
    """Execute blocking + Level 1 baseline scoring + metrics for a split or 40k train slice."""
    truth_df = pd.read_csv(truth_path, dtype={"is_twin": bool})
    dsn = get_psycopg_dsn()

    allowed_ids: set[str] | None = None
    eval_split_gt = truth_df
    if tune_train_slice:
        assert split == "train", "--tune-train-slice only runs on train"
        allowed_ids = select_train_slice_ids(truth_df, target_records=40_000)
        eval_split_gt = truth_df[truth_df["record_id"].isin(allowed_ids)].copy()

    with psycopg.connect(dsn) as conn:
        pairs, block_stats = generate_candidate_pairs_for_split(
            conn,
            split=split,
            max_pair_budget=max_pair_budget,
            allowed_record_ids=allowed_ids,
        )
        rec_map = fetch_split_records(conn, split=split)

    if allowed_ids is not None:
        record_ids = sorted(allowed_ids)
    else:
        record_ids = sorted(rec_map.keys())

    block_eval = evaluate_blocking(pairs, eval_split_gt, split=split)
    scores = score_baseline_pairs(pairs, rec_map)

    if tune_train_slice:
        # Tune baseline threshold strictly on the 40k train slice
        best_thr = threshold
        best_f1 = -1.0
        for cand_thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            lbls = cluster_connected_components(record_ids, pairs, scores, threshold=cand_thr)
            pred_df = cluster_assignments_to_df(record_ids, lbls)
            m = evaluate_clustering(pred_df, eval_split_gt, split=split)
            if m["pairwise_f1"] > best_f1:
                best_f1 = m["pairwise_f1"]
                best_thr = cand_thr
        threshold = best_thr

    labels = cluster_connected_components(record_ids, pairs, scores, threshold=threshold)
    pred_df = cluster_assignments_to_df(record_ids, labels)
    cluster_eval = evaluate_clustering(pred_df, eval_split_gt, split=split)

    return {
        "mode": "train_40k_slice" if tune_train_slice else split,
        "threshold": threshold,
        "blocking_stats": block_stats,
        "blocking_eval": block_eval,
        "clustering_eval": cluster_eval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Level 1 blocking audit and baseline evaluation.")
    parser.add_argument("--split", choices=("train", "dev", "sealed_test"), default="dev")
    parser.add_argument("--tune-train-slice", action="store_true", help="Run & tune on 40k train slice (keeps dev clean).")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--max-pair-budget", type=int, default=800_000)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_level1_baseline(
        split=args.split,
        threshold=args.threshold,
        tune_train_slice=args.tune_train_slice,
        max_pair_budget=args.max_pair_budget,
    )
    print(json.dumps(res, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
