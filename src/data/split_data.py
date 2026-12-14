"""Seeded household-disjoint train / dev / sealed_test splitter with SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_diagnostic_dev_pairs(
    dev_records: pd.DataFrame,
    dev_truth: pd.DataFrame,
    seed: int = 42,
    max_negatives: int = 10_000,
) -> pd.DataFrame:
    """Export known matching and hard-negative non-matching pairs on dev for diagnostic checks."""
    rng = np.random.default_rng(seed)
    merged = dev_records[["record_id"]].merge(dev_truth, on="record_id", how="inner")

    # Known matching pairs (all pairs sharing true_entity_id)
    pos_pairs: list[tuple[str, str, int, str]] = []
    for _, grp in merged.groupby("true_entity_id"):
        rids = sorted(grp["record_id"].tolist())
        for i in range(len(rids)):
            for j in range(i + 1, len(rids)):
                pos_pairs.append((rids[i], rids[j], 1, "same_entity"))

    # Hard negative pairs (same household, different true_entity_id) + random negatives
    neg_pairs: list[tuple[str, str, int, str]] = []
    for _, hh_grp in merged.groupby("household_id"):
        if hh_grp["true_entity_id"].nunique() > 1:
            rows = hh_grp.sort_values("record_id").to_dict("records")
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    if rows[i]["true_entity_id"] != rows[j]["true_entity_id"]:
                        pair_type = "twin_hard_negative" if (rows[i]["is_twin"] and rows[j]["is_twin"]) else "household_hard_negative"
                        neg_pairs.append((rows[i]["record_id"], rows[j]["record_id"], 0, pair_type))

    # Pad up to bounded max_negatives with deterministic random entity-disjoint pairs
    all_rids = merged["record_id"].to_numpy()
    n_dev = len(all_rids)
    max_possible = (n_dev * (n_dev - 1)) // 2
    target_negatives = min(max_negatives, max_possible)
    ent_map = dict(zip(merged["record_id"], merged["true_entity_id"]))
    seen_neg = {(r1, r2) for r1, r2, _, _ in neg_pairs}
    max_attempts = target_negatives * 10 + 100
    attempts = 0
    while len(neg_pairs) < target_negatives and n_dev >= 2 and attempts < max_attempts:
        attempts += 1
        i, j = rng.integers(0, n_dev, size=2)
        if i == j:
            continue
        a, b = str(all_rids[int(i)]), str(all_rids[int(j)])
        r1, r2 = (a, b) if a < b else (b, a)
        if ent_map[r1] != ent_map[r2] and (r1, r2) not in seen_neg:
            seen_neg.add((r1, r2))
            neg_pairs.append((r1, r2, 0, "random_negative"))

    out = pd.DataFrame(pos_pairs + neg_pairs[:max_negatives], columns=["record_id_1", "record_id_2", "label", "pair_type"])
    return out.sort_values(["record_id_1", "record_id_2"]).reset_index(drop=True)


def split_by_household(
    records_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    dev_frac: float = 0.10,
) -> dict[str, pd.DataFrame]:
    """Split deterministically by household_id into train / dev / sealed_test with zero leakage."""
    rng = np.random.default_rng(seed)
    households = np.array(sorted(truth_df["household_id"].unique()))
    rng.shuffle(households)

    n_hh = len(households)
    n_train = int(round(train_frac * n_hh))
    n_dev = int(round(dev_frac * n_hh))

    hh_split: dict[str, str] = {}
    for idx, hh in enumerate(households):
        if idx < n_train:
            hh_split[str(hh)] = "train"
        elif idx < n_train + n_dev:
            hh_split[str(hh)] = "dev"
        else:
            hh_split[str(hh)] = "sealed_test"

    truth_with_split = truth_df.copy()
    truth_with_split["split"] = truth_with_split["household_id"].map(hh_split)

    split_map = dict(zip(truth_with_split["record_id"], truth_with_split["split"]))
    records_with_split = records_df.copy()
    records_with_split["split"] = records_with_split["record_id"].map(split_map)

    # Strict leakage assertions
    train_ents = set(truth_with_split.loc[truth_with_split["split"] == "train", "true_entity_id"])
    dev_ents = set(truth_with_split.loc[truth_with_split["split"] == "dev", "true_entity_id"])
    test_ents = set(truth_with_split.loc[truth_with_split["split"] == "sealed_test", "true_entity_id"])
    assert train_ents.isdisjoint(dev_ents), "Entity leakage between train and dev!"
    assert train_ents.isdisjoint(test_ents), "Entity leakage between train and sealed_test!"
    assert dev_ents.isdisjoint(test_ents), "Entity leakage between dev and sealed_test!"

    train_df = records_with_split[records_with_split["split"] == "train"].sort_values("record_id").reset_index(drop=True)
    dev_df = records_with_split[records_with_split["split"] == "dev"].sort_values("record_id").reset_index(drop=True)
    sealed_df = records_with_split[records_with_split["split"] == "sealed_test"].sort_values("record_id").reset_index(drop=True)
    truth_sorted = truth_with_split.sort_values("record_id").reset_index(drop=True)

    dev_truth = truth_sorted[truth_sorted["split"] == "dev"]
    dev_pairs = build_diagnostic_dev_pairs(dev_df, dev_truth, seed=seed)

    return {
        "train": train_df,
        "dev": dev_df,
        "sealed_test": sealed_df,
        "ground_truth": truth_sorted,
        "dev_pairs": dev_pairs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create seeded entity-disjoint train/dev/sealed_test splits.")
    parser.add_argument("--in-dir", type=Path, default=Path("data/generated"), help="Input directory containing records_all.csv & ground_truth_all.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("data/generated/splits"), help="Output directory for sorted CSV splits")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    args = parser.parse_args()

    records_df = pd.read_csv(args.in_dir / "records_all.csv", dtype=str, keep_default_na=False)
    truth_df = pd.read_csv(args.in_dir / "ground_truth_all.csv", dtype={"is_twin": bool})
    outputs = split_by_household(records_df, truth_df, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}
    for name, df in outputs.items():
        out_path = args.out_dir / f"{name}.csv"
        df.to_csv(out_path, index=False, lineterminator="\n")
        checksums[name] = sha256_file(out_path)
        print(f"{name}.csv: {len(df)} rows | sha256={checksums[name]}")


if __name__ == "__main__":
    main()
