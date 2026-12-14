"""Train-only GroupKFold model comparison, 40k-density OOF calibration, and inference."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psycopg
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.eval.metrics import cluster_assignments_to_df, evaluate_blocking, evaluate_clustering
from src.ingestion.loader import get_psycopg_dsn
from src.matching.baseline import cluster_connected_components
from src.matching.blocking import generate_candidate_pairs_for_split
from src.matching.calibration import PlattCalibrator
from src.matching.clustering import cluster_greedy_average_linkage
from src.matching.features import FEATURE_NAMES, compute_hard_veto_mask, extract_pair_features, fetch_records_for_split


def train_and_calibrate(
    truth_path: Path = Path("data/generated/splits/ground_truth.csv"),
    model_out: Path = Path("models/matcher_v1.joblib"),
    cv_report_out: Path = Path("docs/train_cv_comparison.json"),
    max_pair_budget: int = 2_500_000,
) -> dict[str, Any]:
    """Train LightGBM vs Logistic Regression strictly on Train via GroupKFold + OOF calibration."""
    t_start = time.perf_counter()
    truth_df = pd.read_csv(truth_path, dtype={"is_twin": bool})
    train_gt = truth_df[truth_df["split"] == "train"].copy()
    ent_of = dict(zip(train_gt["record_id"], train_gt["true_entity_id"]))
    hh_of = dict(zip(train_gt["record_id"], train_gt["household_id"]))

    dsn = get_psycopg_dsn()
    with psycopg.connect(dsn) as conn:
        pairs, block_stats = generate_candidate_pairs_for_split(
            conn,
            split="train",
            max_pair_budget=max_pair_budget,
        )
        rec_map = fetch_records_for_split(conn, split="train")

    t_feat = time.perf_counter()
    X = extract_pair_features(pairs, rec_map)
    feat_sec = round(time.perf_counter() - t_feat, 3)

    y = np.array([1 if ent_of[a] == ent_of[b] else 0 for a, b in pairs], dtype=np.int32)
    pair_r1 = np.array([a for a, _ in pairs])
    pair_r2 = np.array([b for _, b in pairs])

    # Assign GroupKFold fold 0..4 strictly per household_id across train records
    train_rids = sorted(rec_map.keys())
    train_hhs = np.array([hh_of[r] for r in train_rids])
    gkf = GroupKFold(n_splits=5)
    rec_fold: dict[str, int] = {}
    dummy = np.zeros(len(train_rids), dtype=np.int8)
    for fold_idx, (_, val_idx) in enumerate(gkf.split(dummy, groups=train_hhs)):
        for idx in val_idx:
            rec_fold[train_rids[int(idx)]] = fold_idx

    f1_arr = np.array([rec_fold[r] for r in pair_r1], dtype=np.int8)
    f2_arr = np.array([rec_fold[r] for r in pair_r2], dtype=np.int8)

    oof_lgb = np.full(len(y), np.nan, dtype=np.float64)
    oof_lr = np.full(len(y), np.nan, dtype=np.float64)

    def _make_lgb() -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=220,
            learning_rate=0.06,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=4,
            verbose=-1,
        )

    def _make_lr() -> Pipeline:
        return Pipeline(
            [
                ("imp", SimpleImputer(missing_values=-1.0, strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=500)),
            ]
        )

    # 5-fold GroupKFold OOF comparison (excluding cross-fold pairs so zero household leakage occurs)
    for k in range(5):
        val_mask = (f1_arr == k) & (f2_arr == k)
        tr_mask = (f1_arr != k) & (f2_arr != k)

        lgb = _make_lgb()
        lgb.fit(X[tr_mask], y[tr_mask])
        oof_lgb[val_mask] = lgb.predict_proba(X[val_mask])[:, 1]

        lr = _make_lr()
        lr.fit(X[tr_mask], y[tr_mask])
        oof_lr[val_mask] = lr.predict_proba(X[val_mask])[:, 1]

    valid_oof = ~np.isnan(oof_lgb)
    cv_metrics = {
        "lightgbm": {
            "oof_roc_auc": round(float(roc_auc_score(y[valid_oof], oof_lgb[valid_oof])), 6),
            "oof_avg_precision": round(float(average_precision_score(y[valid_oof], oof_lgb[valid_oof])), 6),
            "oof_log_loss": round(float(log_loss(y[valid_oof], oof_lgb[valid_oof])), 6),
        },
        "logistic_regression": {
            "oof_roc_auc": round(float(roc_auc_score(y[valid_oof], oof_lr[valid_oof])), 6),
            "oof_avg_precision": round(float(average_precision_score(y[valid_oof], oof_lr[valid_oof])), 6),
            "oof_log_loss": round(float(log_loss(y[valid_oof], oof_lr[valid_oof])), 6),
        },
    }

    winner_name = (
        "lightgbm"
        if cv_metrics["lightgbm"]["oof_avg_precision"] >= cv_metrics["logistic_regression"]["oof_avg_precision"]
        else "logistic_regression"
    )
    winner_oof = oof_lgb if winner_name == "lightgbm" else oof_lr

    # Separate leak-free calibration & 40k-density threshold tuning inside Train:
    # 1) Fit cal_model on folds 0+1, calibrate on fold 2
    cal_tr_mask = (f1_arr <= 1) & (f2_arr <= 1)
    cal_val_mask = (f1_arr == 2) & (f2_arr == 2)
    cal_model = _make_lgb() if winner_name == "lightgbm" else _make_lr()
    cal_model.fit(X[cal_tr_mask], y[cal_tr_mask])
    cal_raw = cal_model.predict_proba(X[cal_val_mask])[:, 1]
    calibrator_tune = PlattCalibrator().fit(cal_raw, y[cal_val_mask])

    # 2) Fit tau_model on folds 0+1+2, score a ~40k-density household-intact slice from folds 3+4
    tau_tr_mask = (f1_arr <= 2) & (f2_arr <= 2)
    tau_model = _make_lgb() if winner_name == "lightgbm" else _make_lr()
    tau_model.fit(X[tau_tr_mask], y[tau_tr_mask])

    tune_rids_pool = [r for r in train_rids if rec_fold[r] in (3, 4)]
    hh_counts: dict[str, int] = {}
    for r in tune_rids_pool:
        hh = hh_of[r]
        hh_counts[hh] = hh_counts.get(hh, 0) + 1

    tune_hhs_seen: set[str] = set()
    running_cnt = 0
    for hh in sorted(hh_counts):
        if running_cnt >= 40_000:
            break
        tune_hhs_seen.add(hh)
        running_cnt += hh_counts[hh]
    tune_rids_set = {r for r in tune_rids_pool if hh_of[r] in tune_hhs_seen}
    tune_gt = train_gt[train_gt["record_id"].isin(tune_rids_set)].copy()

    tune_pair_idx = [i for i, (a, b) in enumerate(pairs) if a in tune_rids_set and b in tune_rids_set]
    tune_pairs = [pairs[i] for i in tune_pair_idx]
    tune_raw = tau_model.predict_proba(X[tune_pair_idx])[:, 1] if tune_pair_idx else np.zeros(0, dtype=np.float64)
    tune_probs = calibrator_tune.transform(tune_raw) if len(tune_raw) else np.zeros(0, dtype=np.float64)
    tune_veto = compute_hard_veto_mask(X[tune_pair_idx]) if tune_pair_idx else np.zeros(0, dtype=bool)

    settings = get_settings()
    tau_sweep: list[dict[str, Any]] = []
    best_tau = settings.tau_merge
    best_f1 = -1.0
    tune_rids_sorted = sorted(tune_rids_set)

    for cand_tau in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        lbls, _ = cluster_greedy_average_linkage(
            record_ids=tune_rids_sorted,
            pairs=tune_pairs,
            probs=tune_probs,
            veto_mask=tune_veto,
            tau_cand=settings.tau_cand,
            tau_merge=cand_tau,
            max_comp_size=settings.max_comp_size,
            max_cluster_size=settings.max_cluster_size,
        )
        pred_df = cluster_assignments_to_df(tune_rids_sorted, lbls)
        m = evaluate_clustering(pred_df, tune_gt, split="train")
        tau_sweep.append(
            {
                "tau_merge": cand_tau,
                "precision": m["pairwise_precision"],
                "recall": m["pairwise_recall"],
                "f1": m["pairwise_f1"],
                "fp": m["fp_pairs"],
                "fn": m["fn_pairs"],
            }
        )
        if m["pairwise_f1"] > best_f1:
            best_f1 = m["pairwise_f1"]
            best_tau = cand_tau

    # Also evaluate naive connected components on the exact same OOF slice for comparison
    cc_lbls = cluster_connected_components(
        record_ids=tune_rids_sorted,
        pairs=tune_pairs,
        scores=[0.0 if v else float(p) for p, v in zip(tune_probs, tune_veto)],
        threshold=best_tau,
    )
    cc_metrics = evaluate_clustering(cluster_assignments_to_df(tune_rids_sorted, cc_lbls), tune_gt, split="train")

    # Fit final model on all Train pairs and final Platt calibrator on all valid OOF scores
    final_calibrator = PlattCalibrator().fit(winner_oof[valid_oof], y[valid_oof])
    final_model = _make_lgb() if winner_name == "lightgbm" else _make_lr()
    final_model.fit(X, y)

    artifact = {
        "model_version": "v1.0.0-lgbm-avglink",
        "winner_name": winner_name,
        "model": final_model,
        "calibrator": final_calibrator,
        "feature_names": FEATURE_NAMES,
        "tau_cand": settings.tau_cand,
        "tau_merge": best_tau,
        "max_comp_size": settings.max_comp_size,
        "max_cluster_size": settings.max_cluster_size,
    }
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_out)

    # Top feature importances if LightGBM won
    top_features: list[dict[str, Any]] = []
    if hasattr(final_model, "feature_importances_"):
        imps = final_model.feature_importances_
        order = np.argsort(imps)[::-1][:12]
        top_features = [{"feature": FEATURE_NAMES[int(idx)], "importance": int(imps[int(idx)])} for idx in order]

    report = {
        "train_blocking_stats": block_stats,
        "feature_extraction_sec": feat_sec,
        "train_pairs_total": int(len(y)),
        "train_positive_rate": round(float(np.mean(y)), 4),
        "cv_comparison": cv_metrics,
        "winner": winner_name,
        "tuned_tau_merge": best_tau,
        "tune_40k_slice_records": len(tune_rids_sorted),
        "tau_sweep_oof_40k": tau_sweep,
        "oof_40k_naive_cc_at_best_tau": cc_metrics,
        "top_feature_importances": top_features,
        "total_train_sec": round(time.perf_counter() - t_start, 2),
    }
    cv_report_out.parent.mkdir(parents=True, exist_ok=True)
    cv_report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def load_model_artifact(model_path: Path = Path("models/matcher_v1.joblib")) -> dict[str, Any]:
    """Load saved classifier + calibrator + clustering thresholds."""
    return joblib.load(model_path)


def score_pairs_with_artifact(
    artifact: dict[str, Any],
    pairs: list[tuple[str, str]],
    rec_map: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract features, calibrated probabilities, and compound veto mask for candidate pairs."""
    X = extract_pair_features(pairs, rec_map)
    if len(X) == 0:
        return X, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    raw_probs = artifact["model"].predict_proba(X)[:, 1]
    cal_probs = artifact["calibrator"].transform(raw_probs)
    veto_mask = compute_hard_veto_mask(X)
    return X, cal_probs, veto_mask


def predict_split(
    split: str,
    model_path: Path = Path("models/matcher_v1.joblib"),
    truth_path: Path = Path("data/generated/splits/ground_truth.csv"),
    out_predictions: Path | None = None,
    out_metrics: Path | None = None,
    max_pair_budget: int = 800_000,
) -> dict[str, Any]:
    """Run full Level 2 blocking -> calibrated scoring -> greedy clustering on a split."""
    t0 = time.perf_counter()
    artifact = load_model_artifact(model_path)
    truth_df = pd.read_csv(truth_path, dtype={"is_twin": bool})

    with psycopg.connect(get_psycopg_dsn()) as conn:
        pairs, block_stats = generate_candidate_pairs_for_split(
            conn,
            split=split,
            max_pair_budget=max_pair_budget,
        )
        rec_map = fetch_records_for_split(conn, split=split)

    X, probs, veto_mask = score_pairs_with_artifact(artifact, pairs, rec_map)
    record_ids = sorted(rec_map.keys())
    labels, cluster_stats = cluster_greedy_average_linkage(
        record_ids=record_ids,
        pairs=pairs,
        probs=probs,
        veto_mask=veto_mask,
        tau_cand=float(artifact["tau_cand"]),
        tau_merge=float(artifact["tau_merge"]),
        max_comp_size=int(artifact["max_comp_size"]),
        max_cluster_size=int(artifact["max_cluster_size"]),
        prefix=f"ENT_{split.upper()}",
    )

    pred_df = cluster_assignments_to_df(record_ids, labels)
    block_eval = evaluate_blocking(pairs, truth_df, split=split)
    cluster_eval = evaluate_clustering(pred_df, truth_df, split=split)

    # Also check naive CC on same probabilities to quantify anti-chaining improvement
    cc_labels = cluster_connected_components(
        record_ids=record_ids,
        pairs=pairs,
        scores=[0.0 if v else float(p) for p, v in zip(probs, veto_mask)],
        threshold=float(artifact["tau_merge"]),
    )
    naive_cc_eval = evaluate_clustering(cluster_assignments_to_df(record_ids, cc_labels), truth_df, split=split)

    if out_predictions is not None:
        out_predictions.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(out_predictions, index=False, lineterminator="\n")

    summary = {
        "split": split,
        "model_version": artifact["model_version"],
        "tau_merge": artifact["tau_merge"],
        "blocking_stats": block_stats,
        "blocking_eval": block_eval,
        "clustering_stats": cluster_stats,
        "clustering_eval": cluster_eval,
        "naive_cc_eval": naive_cc_eval,
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    if out_metrics is not None:
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        out_metrics.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Level 2 model on Train or evaluate a split.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train", help="Train + GroupKFold CV + 40k-density OOF calibrate on Train only.")
    p_tr.add_argument("--model-out", type=Path, default=Path("models/matcher_v1.joblib"))
    p_tr.add_argument("--cv-report-out", type=Path, default=Path("docs/train_cv_comparison.json"))

    p_ev = sub.add_parser("predict", help="Evaluate trained model on dev or sealed_test.")
    p_ev.add_argument("--split", choices=("dev", "sealed_test"), required=True)
    p_ev.add_argument("--model-path", type=Path, default=Path("models/matcher_v1.joblib"))
    p_ev.add_argument("--out-predictions", type=Path, default=None)
    p_ev.add_argument("--out-metrics", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "train":
        res = train_and_calibrate(model_out=args.model_out, cv_report_out=args.cv_report_out)
        print(json.dumps(res, indent=2))
    else:
        res = predict_split(
            split=args.split,
            model_path=args.model_path,
            out_predictions=args.out_predictions,
            out_metrics=args.out_metrics,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
