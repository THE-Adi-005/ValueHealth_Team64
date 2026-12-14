"""Compute exact verified dataset statistics for DATA.md from generated splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    splits_dir = Path("data/generated/splits")
    gt = pd.read_csv(splits_dir / "ground_truth.csv", dtype={"is_twin": bool})
    dfs = {
        name: pd.read_csv(splits_dir / f"{name}.csv", dtype=str, keep_default_na=False)
        for name in ("train", "dev", "sealed_test")
    }
    all_rec = pd.concat(dfs.values(), ignore_index=True)

    summary = {
        "total_records": len(all_rec),
        "splits": {
            name: {
                "records": len(df),
                "entities": int(gt.loc[gt["split"] == name, "true_entity_id"].nunique()),
                "households": int(gt.loc[gt["split"] == name, "household_id"].nunique()),
                "twin_records": int(gt.loc[(gt["split"] == name) & (gt["is_twin"]), "record_id"].count()),
            }
            for name, df in dfs.items()
        },
        "source_counts": all_rec["source_system"].value_counts().to_dict(),
        "missing_rates": {
            col: round(float((all_rec[col] == "").mean()), 4)
            for col in ("raw_name", "raw_dob", "raw_gender", "raw_phone", "raw_address", "raw_member_id")
        },
        "clean_record_share": round(float((gt["corruption_tags"] == "clean").mean()), 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
