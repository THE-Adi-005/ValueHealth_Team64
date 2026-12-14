"""CLI to normalize and load split CSVs (train, dev, sealed_test, or late_batch) into PostgreSQL."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import psycopg

from src.ingestion.adapters import SourceAdapterRegistry, build_default_registry
from src.ingestion.loader import apply_sql_file, bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record


def iter_normalized_csv(
    csv_path: Path,
    split_name: str,
    registry: SourceAdapterRegistry,
    batch_id: str = "initial",
    chunksize: int = 25_000,
) -> Iterable[list[dict]]:
    """Stream CSV chunks, extract source formats via registry, and normalize records."""
    for chunk in pd.read_csv(csv_path, chunksize=chunksize, dtype=str, keep_default_na=False):
        rows = chunk.to_dict(orient="records")
        yield [normalize_record(r, registry=registry, split=split_name, batch_id=batch_id) for r in rows]


def load_splits_into_postgres(
    splits_dir: Path,
    splits: tuple[str, ...] = ("train", "dev", "sealed_test"),
    apply_schema: bool = False,
    schema_path: Path = Path("db/001_schema.sql"),
    database_url: str | None = None,
) -> dict[str, int]:
    """Load split CSVs idempotently into PostgreSQL source_records and return inserted counts."""
    registry = build_default_registry()
    dsn = get_psycopg_dsn(database_url)
    counts: dict[str, int] = {}

    with psycopg.connect(dsn) as conn:
        if apply_schema:
            apply_sql_file(conn, schema_path)

        for split_name in splits:
            csv_path = splits_dir / f"{split_name}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Split CSV not found: {csv_path}")
            t0 = time.perf_counter()
            inserted_split = 0
            for batch in iter_normalized_csv(csv_path, split_name=split_name, registry=registry):
                inserted_split += bulk_load_records(conn, batch)
            dt = time.perf_counter() - t0
            counts[split_name] = inserted_split
            print(f"[{split_name}] loaded {inserted_split} new rows from {csv_path} in {dt:.2f}s")

        with conn.cursor() as cur:
            cur.execute("ANALYZE source_records;")
        conn.commit()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize and load split CSVs into PostgreSQL.")
    parser.add_argument("--splits-dir", type=Path, default=Path("data/generated/splits"))
    parser.add_argument("--apply-schema", action="store_true", help="Apply db/001_schema.sql before loading.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    counts = load_splits_into_postgres(args.splits_dir, apply_schema=args.apply_schema)
    total_dt = time.perf_counter() - t_start
    print(f"Total inserted: {sum(counts.values())} rows in {total_dt:.2f}s")


if __name__ == "__main__":
    main()
