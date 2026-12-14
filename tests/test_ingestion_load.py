"""Tests for CSV ingestion, bulk COPY loading, and idempotency."""

from __future__ import annotations

import psycopg

from src.ingestion.adapters import SourceAdapterSpec, build_default_registry
from src.ingestion.loader import bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record


def test_bulk_copy_loader_and_idempotency() -> None:
    reg = build_default_registry()
    reg.register(
        SourceAdapterSpec(
            source_system="telehealth",
            field_map={
                "record_id": "record_id",
                "record_date": "record_date",
                "raw_name": "raw_name",
                "raw_dob": "raw_dob",
                "raw_gender": "raw_gender",
                "raw_phone": "raw_phone",
                "raw_address": "raw_address",
                "raw_member_id": "raw_member_id",
            },
            date_formats=("%Y-%m-%d",),
            extra_fields=("blood_group",),
        )
    )

    sample = [
        normalize_record(
            {
                "record_id": "__LOAD_TEST_1__",
                "source_system": "clinic",
                "split": "train",
                "record_date": "2024-02-15",
                "raw_name": "Alice Walker",
                "raw_dob": "1988-07-04",
                "raw_gender": "F",
                "raw_phone": "+1-555-345-6789",
                "raw_address": "10 Main St, Austin, TX 78701",
                "raw_member_id": "****123456",
            },
            registry=reg,
        ),
        normalize_record(
            {
                "record_id": "__LOAD_TEST_2__",
                "source_system": "telehealth",
                "split": "late_batch",
                "record_date": "2024-08-01",
                "raw_name": "Walker, Alice",
                "raw_dob": "",
                "raw_gender": "Female",
                "raw_phone": "0000000000",
                "raw_address": "",
                "raw_member_id": "",
                "blood_group": "A+",
            },
            registry=reg,
        ),
    ]

    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.transaction():
            inserted_1 = bulk_load_records(conn, sample, commit=False)
            assert inserted_1 == 2
            # Re-running exact same records should insert 0 due to ON CONFLICT DO NOTHING
            inserted_2 = bulk_load_records(conn, sample, commit=False)
            assert inserted_2 == 0

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT extra_attributes, phone_norm FROM source_records WHERE record_id = %s",
                    ("__LOAD_TEST_2__",),
                )
                extra, phone = cur.fetchone()
                assert extra == {"blood_group": "A+"}
                assert phone is None
            raise psycopg.Rollback()
