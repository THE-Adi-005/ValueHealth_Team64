"""Capture repeatable EXPLAIN (ANALYZE, BUFFERS) plans before and after blocking indexes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import psycopg

from src.ingestion.loader import apply_sql_file, get_psycopg_dsn


def _fetch_sample_probe(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """Select one real populated train record so query plans reflect realistic row hits."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT dmeta_last, birth_year, dob_norm, dmeta_first, phone_norm, full_name_norm
            FROM source_records
            WHERE split = 'train'
              AND dmeta_last IS NOT NULL
              AND birth_year IS NOT NULL
              AND dob_norm IS NOT NULL
              AND dmeta_first IS NOT NULL
              AND phone_norm IS NOT NULL
              AND full_name_norm IS NOT NULL
            ORDER BY record_id
            LIMIT 1;
            """
        )
        row = cur.fetchone()
    if row is None:
        raise RuntimeError("No populated rows in source_records (split='train'). Load data first!")
    return {
        "dmeta_last": row[0],
        "birth_year": row[1],
        "dob_norm": row[2],
        "dmeta_first": row[3],
        "phone_norm": row[4],
        "full_name_norm": row[5],
    }


def _explain_query(conn: psycopg.Connection[Any], sql: str, params: tuple[Any, ...]) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return [r[0] for r in cur.fetchall()]


def run_benchmark(stage: str, out_dir: Path = Path("docs"), apply_indexes: bool = False) -> Path:
    """Run the 4 Track E blocking query plans and save full EXPLAIN ANALYZE evidence."""
    dsn = get_psycopg_dsn()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"plans_{stage}.txt"

    with psycopg.connect(dsn) as conn:
        if apply_indexes:
            apply_sql_file(conn, Path("db/002_indexes.sql"))
            with conn.cursor() as cur:
                cur.execute("ANALYZE source_records;")
            conn.commit()

        probe = _fetch_sample_probe(conn)
        sections: list[str] = [
            f"=== EXPLAIN (ANALYZE, BUFFERS) STAGE: {stage.upper()} ===",
            f"Probe values from train: {probe}",
            "",
        ]

        queries: list[tuple[str, str, tuple[Any, ...], bool]] = [
            (
                "1. Pass 1: Phonetic Surname + Birth Year (split-isolated)",
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT record_id, full_name_norm, dob_norm
                FROM source_records
                WHERE split = 'train' AND dmeta_last = %s AND birth_year = %s
                """,
                (probe["dmeta_last"], probe["birth_year"]),
                False,
            ),
            (
                "2. Pass 2: Exact DOB + Phonetic First Name (split-isolated)",
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT record_id, full_name_norm, last_name_norm
                FROM source_records
                WHERE split = 'train' AND dob_norm = %s AND dmeta_first = %s
                """,
                (probe["dob_norm"], probe["dmeta_first"]),
                False,
            ),
            (
                "3. Pass 3: Exact Normalized Phone (split-isolated)",
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT record_id, full_name_norm, dob_norm
                FROM source_records
                WHERE split = 'train' AND phone_norm = %s
                """,
                (probe["phone_norm"],),
                False,
            ),
            (
                "4. Pass 5: Bounded Fuzzy Trigram Name Top-25 (pg_trgm % + <->)",
                """
                EXPLAIN (ANALYZE, BUFFERS)
                SELECT record_id, full_name_norm, similarity(full_name_norm, %s) AS sim
                FROM source_records
                WHERE split = 'train' AND full_name_norm %% %s
                ORDER BY full_name_norm <-> %s
                LIMIT 25
                """,
                (probe["full_name_norm"], probe["full_name_norm"], probe["full_name_norm"]),
                True,
            ),
        ]

        print(f"\n=== Query Plan Summary ({stage.upper()}) ===")
        for title, sql, params, is_trgm in queries:
            if is_trgm:
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute("SET LOCAL pg_trgm.similarity_threshold = 0.45;")
                        cur.execute(sql, params)
                        plan_lines = [r[0] for r in cur.fetchall()]
            else:
                plan_lines = _explain_query(conn, sql, params)

            exec_line = next((l.strip() for l in plan_lines if "Execution Time:" in l), "n/a")
            top_node = next((l.strip() for l in plan_lines if "Scan" in l or "Limit" in l), plan_lines[0].strip())
            print(f"- {title}\n  Plan node: {top_node}\n  {exec_line}")

            sections.append(f"--- {title} ---")
            sections.extend(plan_lines)
            sections.append("")

        if stage == "after":
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT indexrelname, idx_scan, idx_tup_read, idx_tup_fetch
                    FROM pg_stat_user_indexes
                    WHERE relname = 'source_records'
                    ORDER BY indexrelname;
                    """
                )
                idx_stats = cur.fetchall()
            sections.append("--- pg_stat_user_indexes (source_records) ---")
            print("\nIndex scan counters (source_records):")
            for name, scans, tup_read, tup_fetch in idx_stats:
                line = f"  {name}: idx_scan={scans}, tup_read={tup_read}, tup_fetch={tup_fetch}"
                print(line)
                sections.append(line)

    out_path.write_text("\n".join(sections) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved full plans -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Postgres blocking query plans.")
    parser.add_argument("--stage", choices=("before", "after"), required=True)
    parser.add_argument("--apply-indexes", action="store_true", help="Apply db/002_indexes.sql before running after stage.")
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()

    run_benchmark(stage=args.stage, out_dir=args.out_dir, apply_indexes=args.apply_indexes)


if __name__ == "__main__":
    main()
