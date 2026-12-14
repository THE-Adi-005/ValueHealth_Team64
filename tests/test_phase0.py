"""Phase 0 verification tests: normalization, adapters, DB immutability/constraints, and split hygiene."""

from __future__ import annotations

import os
import psycopg
import pytest

from src.data.generate_data import generate_dataset
from src.data.split_data import split_by_household
from src.ingestion.adapters import SourceAdapterSpec, build_default_registry
from src.ingestion.loader import bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record


def test_placeholder_nulling_and_heterogeneous_sources() -> None:
    reg = build_default_registry()

    lab_row = normalize_record(
        {
            "record_id": "REC_UNIT_1",
            "source_system": "lab",
            "split": "train",
            "record_date": "2024-05-01",
            "raw_name": "SMITH, JONATHAN A.",
            "raw_dob": "12/04/1985",
            "raw_gender": "M",
            "raw_phone": "0000000000",
            "raw_address": "123 Oak St Apt 4, Austin, TX 78701",
            "raw_member_id": "AB-XXXX-5678",
        },
        registry=reg,
    )
    assert lab_row["first_name_norm"] == "jonathan"
    assert lab_row["last_name_norm"] == "smith"
    assert lab_row["dmeta_last"] == "SM0"
    assert str(lab_row["dob_norm"]) == "1985-04-12"
    assert lab_row["phone_norm"] is None  # junk placeholder nulled!
    assert lab_row["postal_code"] == "78701"
    assert lab_row["house_number_norm"] == "123"
    assert lab_row["member_id_norm"] == "AB5678"

    dirty_row = normalize_record(
        {
            "record_id": "REC_UNIT_2",
            "source_system": "pharmacy",
            "split": "train",
            "raw_name": "UNKNOWN",
            "raw_dob": "1900-01-01",
            "raw_gender": "n/a",
            "raw_phone": "9999999999",
            "raw_address": "N/A",
            "raw_member_id": "0000",
        },
        registry=reg,
    )
    assert dirty_row["full_name_norm"] is None
    assert dirty_row["dob_norm"] is None
    assert dirty_row["gender_norm"] == "U"
    assert dirty_row["phone_norm"] is None
    assert dirty_row["address_norm"] is None
    assert dirty_row["member_id_norm"] is None


def test_source5_adapter_registration_and_extra_field() -> None:
    reg = build_default_registry()
    reg.register(
        SourceAdapterSpec(
            source_system="telehealth",
            field_map={
                "record_id": "visit_id",
                "record_date": "visit_date",
                "raw_name": "patient_full_name",
                "raw_dob": "birth_date",
                "raw_gender": "sex",
                "raw_phone": "mobile",
                "raw_address": "home_addr",
                "raw_member_id": "policy_no",
            },
            date_formats=("%d-%b-%Y", "%Y-%m-%d"),
            extra_fields=("blood_group",),
        )
    )
    rec = normalize_record(
        {
            "visit_id": "REC_UNIT_S5",
            "source_system": "telehealth",
            "split": "late_batch",
            "visit_date": "2025-01-10",
            "patient_full_name": "Dr. Catherine Reyes",
            "birth_date": "14-Feb-1990",
            "sex": "Female",
            "mobile": "+1-512-555-0199",
            "home_addr": "45 Pine Rd, Dallas, TX 75201",
            "policy_no": "****998877",
            "blood_group": "O+",
        },
        registry=reg,
    )
    assert rec["first_name_norm"] == "catherine"
    assert rec["last_name_norm"] == "reyes"
    assert rec["gender_norm"] == "F"
    assert rec["phone_norm"] == "5125550199"
    assert rec["extra_attributes"] == {"blood_group": "O+"}


def test_household_disjoint_split_and_determinism() -> None:
    rec1, tr1 = generate_dataset(n_records=400, seed=42)
    rec2, tr2 = generate_dataset(n_records=400, seed=42)
    assert rec1.equals(rec2)
    assert tr1.equals(tr2)

    splits = split_by_household(rec1, tr1, seed=42)
    gt = splits["ground_truth"]
    t_ents = set(gt.loc[gt["split"] == "train", "true_entity_id"])
    d_ents = set(gt.loc[gt["split"] == "dev", "true_entity_id"])
    s_ents = set(gt.loc[gt["split"] == "sealed_test", "true_entity_id"])
    assert t_ents.isdisjoint(d_ents)
    assert t_ents.isdisjoint(s_ents)
    assert d_ents.isdisjoint(s_ents)


def test_postgres_immutability_trigger_and_constraints() -> None:
    dsn = get_psycopg_dsn()
    with psycopg.connect(dsn) as conn:
        rec = normalize_record(
            {
                "record_id": "REC_TEST_DB_1",
                "source_system": "clinic",
                "split": "train",
                "raw_name": "Test Trigger",
                "raw_dob": "1990-01-01",
                "raw_gender": "M",
            }
        )
        # Outer transaction rolls back cleanly so test leaves zero side effects
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO source_records (record_id, source_system, split, raw_name)
                    VALUES (%s, %s, %s, %s)
                    """,
                    (rec["record_id"], rec["source_system"], rec["split"], rec["raw_name"]),
                )
                with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
                    with conn.transaction():
                        cur.execute("UPDATE source_records SET raw_name = 'x' WHERE record_id = %s", (rec["record_id"],))
                with pytest.raises(psycopg.errors.RaiseException, match="immutable"):
                    with conn.transaction():
                        cur.execute("DELETE FROM source_records WHERE record_id = %s", (rec["record_id"],))

                cur.execute(
                    "INSERT INTO entities (entity_id, split, canonical_name) VALUES ('ENT_TEST_1', 'train', 'test trigger'), ('ENT_TEST_2', 'train', 'test trigger 2')"
                )
                cur.execute(
                    """
                    INSERT INTO record_entity_links (record_id, entity_id, match_score, rule_or_model_version, decision_source)
                    VALUES (%s, 'ENT_TEST_1', 0.95, 'v0.1', 'auto')
                    """,
                    (rec["record_id"],),
                )
                with pytest.raises(psycopg.errors.UniqueViolation):
                    with conn.transaction():
                        cur.execute(
                            """
                            INSERT INTO record_entity_links (record_id, entity_id, match_score, rule_or_model_version, decision_source)
                            VALUES (%s, 'ENT_TEST_2', 0.90, 'v0.1', 'auto')
                            """,
                            (rec["record_id"],),
                        )
            raise psycopg.Rollback()
