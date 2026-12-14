"""Single-command pipeline orchestrator and predictions validator for rehearsal & fresh clones."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg

from src.config import get_settings
from src.data.generate_data import generate_dataset
from src.data.split_data import split_by_household
from src.eval.error_analysis import analyze_errors
from src.ingestion.ingest_splits import load_splits_into_postgres
from src.ingestion.loader import apply_sql_file, get_psycopg_dsn
from src.matching.blocking import generate_candidate_pairs_for_split
from src.matching.features import fetch_records_for_split
from src.matching.incremental import persist_split_clusters
from src.matching.model import load_model_artifact, predict_split, score_pairs_with_artifact, train_and_calibrate
from src.matching.review import classify_review_pairs, populate_review_queue


def validate_predictions_csv(pred_path: Path, split_csv: Path, max_allowed_cluster: int = 25) -> dict[str, Any]:
    """Validate submission predictions CSV invariants (exact IDs, zero nulls, healthy cluster sizes)."""
    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file missing: {pred_path}")

    pred_df = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
    split_df = pd.read_csv(split_csv, dtype=str, keep_default_na=False)

    assert list(pred_df.columns) == ["record_id", "entity_id"], f"Unexpected columns: {pred_df.columns.tolist()}"
    assert len(pred_df) == len(split_df), f"Row count mismatch: {len(pred_df)} != {len(split_df)}"
    assert (pred_df["record_id"] != "").all() and (pred_df["entity_id"] != "").all(), "Null/empty IDs found"
    assert set(pred_df["record_id"]) == set(split_df["record_id"]), "Record ID set mismatch against split CSV"

    sizes = pred_df.groupby("entity_id").size()
    max_sz = int(sizes.max())
    assert max_sz <= max_allowed_cluster, f"Runaway cluster detected: max_cluster_size={max_sz} > {max_allowed_cluster}"

    return {
        "predictions_file": str(pred_path),
        "rows": int(len(pred_df)),
        "unique_entities": int(len(sizes)),
        "max_cluster_size": max_sz,
        "singleton_rate": round(float((sizes == 1).mean()), 4),
        "valid": True,
    }


def run_eval_and_persist(
    split: str,
    model_path: Path = Path("models/matcher_v1.joblib"),
    pred_out: Path | None = None,
    metrics_out: Path | None = None,
    error_out: Path | None = None,
) -> dict[str, Any]:
    """Predict on split, persist review queue & clusters to Postgres, validate CSV, and analyze errors."""
    t0 = time.perf_counter()
    pred_path = pred_out or Path(f"predictions_{split}.csv")
    metrics_path = metrics_out or Path(f"docs/final_{split}_metrics.json")
    err_path = error_out or Path(f"docs/{split}_error_analysis.json")
    split_csv = Path(f"data/generated/splits/{split}.csv")

    summary = predict_split(
        split=split,
        model_path=model_path,
        out_predictions=pred_path,
        out_metrics=metrics_path,
    )
    validation = validate_predictions_csv(pred_path, split_csv=split_csv)

    artifact = load_model_artifact(model_path)
    settings = get_settings()
    with psycopg.connect(get_psycopg_dsn()) as conn:
        pairs, _ = generate_candidate_pairs_for_split(conn, split=split)
        rec_map = fetch_records_for_split(conn, split=split)
        X, probs, veto_mask = score_pairs_with_artifact(artifact, pairs, rec_map)
        review_items = classify_review_pairs(
            pairs=pairs,
            probs=probs,
            veto_mask=veto_mask,
            X=X,
            tau_review_low=settings.tau_review_low,
            tau_review_high=settings.tau_review_high,
        )
        review_summary = populate_review_queue(conn, split=split, review_items=review_items)

        pred_df = pd.read_csv(pred_path, dtype=str)
        labels = dict(zip(pred_df["record_id"], pred_df["entity_id"]))
        persisted_links = persist_split_clusters(conn, split=split, labels=labels, model_version=artifact["model_version"])

    err_summary = analyze_errors(pred_path=pred_path, split=split, out_json=err_path)

    return {
        "split": split,
        "metrics": summary,
        "validation": validation,
        "review_queue": review_summary,
        "persisted_links": persisted_links,
        "error_analysis_summary": {
            "false_merges_fp": err_summary["false_merges_fp"],
            "missed_links_fn": err_summary["missed_links_fn"],
            "fp_by_lookalike_type": err_summary["fp_breakdown"]["by_lookalike_type"],
            "fn_by_pipeline_stage": err_summary["fn_breakdown"]["by_pipeline_stage"],
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_fresh_clone_all(target_split: str = "dev") -> dict[str, Any]:
    """Full reproducible fresh-clone run: generate -> split -> schema/load/indexes -> train -> eval."""
    gen_dir = Path("data/generated")
    splits_dir = gen_dir / "splits"
    gen_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    rec_df, truth_df = generate_dataset(n_records=200_000, seed=42)
    rec_df.to_csv(gen_dir / "records_all.csv", index=False, lineterminator="\n")
    truth_df.to_csv(gen_dir / "ground_truth_all.csv", index=False, lineterminator="\n")

    outputs = split_by_household(rec_df, truth_df, seed=42)
    for name, df in outputs.items():
        df.to_csv(splits_dir / f"{name}.csv", index=False, lineterminator="\n")

    with psycopg.connect(get_psycopg_dsn()) as conn:
        apply_sql_file(conn, Path("db/001_schema.sql"))
        apply_sql_file(conn, Path("db/004_curation_history.sql"))

    load_splits_into_postgres(splits_dir=splits_dir)
    with psycopg.connect(get_psycopg_dsn()) as conn:
        apply_sql_file(conn, Path("db/002_indexes.sql"))
        with conn.cursor() as cur:
            cur.execute("ANALYZE source_records;")
        conn.commit()

    train_report = train_and_calibrate()
    eval_report = run_eval_and_persist(split=target_split)
    return {"train": train_report, "eval": eval_report}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full fresh-clone or single-split evaluation + validation.")
    parser.add_argument("--mode", choices=("eval", "full"), default="eval")
    parser.add_argument("--split", choices=("dev", "sealed_test"), default="dev")
    parser.add_argument("--pred-out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "full":
        res = run_fresh_clone_all(target_split=args.split)
    else:
        res = run_eval_and_persist(split=args.split, pred_out=args.pred_out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
