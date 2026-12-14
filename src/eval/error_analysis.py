"""Detailed error analysis of false merges and missed links by source system and field/corruption."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg

from src.eval.metrics import compute_true_pairs
from src.ingestion.loader import get_psycopg_dsn
from src.matching.blocking import generate_candidate_pairs_for_split


def analyze_errors(
    pred_path: Path,
    split: str = "dev",
    truth_path: Path = Path("data/generated/splits/ground_truth.csv"),
    records_path: Path | None = None,
    out_json: Path | None = Path("docs/dev_error_analysis.json"),
) -> dict[str, Any]:
    """Break down false merges (FP) and missed links (FN) by source pair, lookalike type, and corruption."""
    pred_df = pd.read_csv(pred_path, dtype=str)
    truth_df = pd.read_csv(truth_path, dtype={"is_twin": bool})
    gt_split = truth_df[truth_df["split"] == split].copy()

    rec_csv = records_path or Path(f"data/generated/splits/{split}.csv")
    rec_df = pd.read_csv(rec_csv, dtype=str, keep_default_na=False)
    src_of = dict(zip(rec_df["record_id"], rec_df["source_system"]))

    ent_true = dict(zip(gt_split["record_id"], gt_split["true_entity_id"]))
    hh_of = dict(zip(gt_split["record_id"], gt_split["household_id"]))
    twin_of = dict(zip(gt_split["record_id"], gt_split["is_twin"]))
    tags_of = dict(zip(gt_split["record_id"], gt_split["corruption_tags"]))

    true_pairs = compute_true_pairs(gt_split, split=split)

    # Materialize predicted pairs (exact per predicted cluster)
    pred_pairs: set[tuple[str, str]] = set()
    for _, grp in pred_df.groupby("entity_id", sort=False):
        if len(grp) < 2:
            continue
        rids = sorted(grp["record_id"].tolist())
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                pred_pairs.add((rids[i], rids[j]))

    fp_pairs = sorted(pred_pairs - true_pairs)
    fn_pairs = sorted(true_pairs - pred_pairs)

    # Check which missed links were missed at blocking vs scored/clustered out
    with psycopg.connect(get_psycopg_dsn()) as conn:
        blocked_pairs_list, _ = generate_candidate_pairs_for_split(conn, split=split)
    blocked_set = set(blocked_pairs_list)

    fp_by_source = Counter()
    fp_lookalike = Counter()
    for a, b in fp_pairs:
        s_pair = " <-> ".join(sorted([src_of.get(a, "?"), src_of.get(b, "?")]))
        fp_by_source[s_pair] += 1
        if hh_of[a] == hh_of[b]:
            if twin_of[a] and twin_of[b]:
                fp_lookalike["twin_collision"] += 1
            else:
                fp_lookalike["household_relative_collision"] += 1
        else:
            fp_lookalike["unrelated_collision"] += 1

    fn_by_source = Counter()
    fn_by_tag = Counter()
    fn_stage = Counter()
    for a, b in fn_pairs:
        s_pair = " <-> ".join(sorted([src_of.get(a, "?"), src_of.get(b, "?")]))
        fn_by_source[s_pair] += 1
        if (a, b) in blocked_set or (b, a) in blocked_set:
            fn_stage["blocked_then_rejected_by_model_or_clustering"] += 1
        else:
            fn_stage["missed_by_blocking"] += 1

        combined_tags = set()
        for t in (tags_of.get(a, ""), tags_of.get(b, "")):
            for part in str(t).split("|"):
                if part and part != "clean":
                    combined_tags.add(part)
        if not combined_tags:
            fn_by_tag["clean_cross_format_only"] += 1
        else:
            for part in combined_tags:
                fn_by_tag[part] += 1

    # Also evaluate missed field rates among FN vs TP
    missing_fields_fn = Counter()
    for field in ("raw_dob", "raw_gender", "raw_phone", "raw_address", "raw_member_id"):
        fmap = dict(zip(rec_df["record_id"], rec_df[field]))
        missing_fields_fn[field] = sum(1 for a, b in fn_pairs if not fmap.get(a) or not fmap.get(b))

    report = {
        "split": split,
        "total_true_pairs": len(true_pairs),
        "total_pred_pairs": len(pred_pairs),
        "false_merges_fp": len(fp_pairs),
        "missed_links_fn": len(fn_pairs),
        "fp_breakdown": {
            "by_lookalike_type": dict(fp_lookalike),
            "by_source_pair": dict(fp_by_source.most_common()),
        },
        "fn_breakdown": {
            "by_pipeline_stage": dict(fn_stage),
            "by_source_pair": dict(fn_by_source.most_common()),
            "by_corruption_tag": dict(fn_by_tag.most_common()),
            "pairs_with_missing_field": dict(missing_fields_fn),
        },
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze false merges and missed links by source and field.")
    parser.add_argument("--pred-path", type=Path, default=Path("data/generated/dev_predictions.csv"))
    parser.add_argument("--split", choices=("dev", "sealed_test"), default="dev")
    parser.add_argument("--out-json", type=Path, default=Path("docs/dev_error_analysis.json"))
    args = parser.parse_args()

    res = analyze_errors(pred_path=args.pred_path, split=args.split, out_json=args.out_json)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
