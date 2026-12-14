"""Fast, idempotent, parameterized PostgreSQL loader for source_records."""

import json
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import psycopg

from src.config import get_settings

SOURCE_COLUMNS = (
    "record_id",
    "source_system",
    "split",
    "batch_id",
    "record_date",
    "raw_name",
    "raw_dob",
    "raw_gender",
    "raw_phone",
    "raw_address",
    "raw_member_id",
    "extra_attributes",
    "first_name_norm",
    "middle_name_norm",
    "last_name_norm",
    "full_name_norm",
    "dmeta_first",
    "dmeta_last",
    "dob_norm",
    "birth_year",
    "birth_month",
    "birth_day",
    "gender_norm",
    "phone_norm",
    "address_norm",
    "house_number_norm",
    "postal_code",
    "member_id_norm",
)


def get_psycopg_dsn(database_url: str | None = None) -> str:
    """Convert SQLAlchemy-style URL to a pure psycopg connection string."""
    url = database_url or get_settings().database_url
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def apply_sql_file(conn: psycopg.Connection[Any], sql_path: str | Path) -> None:
    """Execute a SQL migration/schema file inside a transaction."""
    sql_text = Path(sql_path).read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql_text)
    conn.commit()


def _to_db_tuple(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Convert a normalized record dict into an ordered tuple matching SOURCE_COLUMNS."""
    rec_date = rec.get("record_date")
    if isinstance(rec_date, date):
        rec_date_val: Any = rec_date
    elif rec_date in (None, ""):
        rec_date_val = None
    else:
        rec_date_val = str(rec_date)

    extra = rec.get("extra_attributes") or {}
    return (
        rec["record_id"],
        rec["source_system"],
        rec["split"],
        rec.get("batch_id", "initial"),
        rec_date_val,
        rec.get("raw_name"),
        rec.get("raw_dob"),
        rec.get("raw_gender"),
        rec.get("raw_phone"),
        rec.get("raw_address"),
        rec.get("raw_member_id"),
        json.dumps(extra, sort_keys=True),
        rec.get("first_name_norm"),
        rec.get("middle_name_norm"),
        rec.get("last_name_norm"),
        rec.get("full_name_norm"),
        rec.get("dmeta_first"),
        rec.get("dmeta_last"),
        rec.get("dob_norm"),
        rec.get("birth_year"),
        rec.get("birth_month"),
        rec.get("birth_day"),
        rec.get("gender_norm", "U"),
        rec.get("phone_norm"),
        rec.get("address_norm"),
        rec.get("house_number_norm"),
        rec.get("postal_code"),
        rec.get("member_id_norm"),
    )


def bulk_load_records(
    conn: psycopg.Connection[Any],
    records: Iterable[dict[str, Any]],
    commit: bool = True,
) -> int:
    """Idempotently bulk-load normalized records via temp-table COPY + ON CONFLICT DO NOTHING."""
    col_list = ", ".join(SOURCE_COLUMNS)
    inserted = 0
    with conn.cursor() as cur:
        cur.execute(
            "CREATE TEMP TABLE IF NOT EXISTS _stg_source_records (LIKE source_records INCLUDING DEFAULTS) ON COMMIT DROP;"
        )
        cur.execute("TRUNCATE TABLE _stg_source_records;")
        with cur.copy(f"COPY _stg_source_records ({col_list}) FROM STDIN") as copy:
            for rec in records:
                copy.write_row(_to_db_tuple(rec))
        cur.execute(
            f"""
            INSERT INTO source_records ({col_list})
            SELECT {col_list} FROM _stg_source_records
            ON CONFLICT (record_id) DO NOTHING;
            """
        )
        inserted = cur.rowcount or 0
    if commit:
        conn.commit()
    return inserted
