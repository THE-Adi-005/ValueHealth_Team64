"""End-to-end simulation of the 09:00 kickoff twists (5th source + extra field + late batch) using real trained model."""

from __future__ import annotations

import psycopg

from src.ingestion.adapters import SourceAdapterSpec, build_default_registry
from src.ingestion.loader import bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record
from src.matching.incremental import link_late_batch
from src.matching.model import load_model_artifact


def test_real_model_kickoff_source5_late_batch_and_twin_defense() -> None:
    artifact = load_model_artifact()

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

    existing_patient = normalize_record(
        {
            "record_id": "__KICK_EXIST_P1__",
            "source_system": "clinic",
            "split": "late_batch",
            "raw_name": "Katherine Elizabeth Brooks",
            "raw_dob": "1983-06-15",
            "raw_gender": "F",
            "raw_phone": "+1-415-821-4400",
            "raw_address": "220 Market St, San Francisco, CA 94105",
            "raw_member_id": "****556677",
        },
        registry=reg,
    )
    existing_twin = normalize_record(
        {
            "record_id": "__KICK_EXIST_TWIN__",
            "source_system": "clinic",
            "split": "late_batch",
            "raw_name": "Kenneth Robert Brooks",
            "raw_dob": "1983-06-15",
            "raw_gender": "M",
            "raw_phone": "+1-415-821-4400",
            "raw_address": "220 Market St, San Francisco, CA 94105",
            "raw_member_id": "****991122",
        },
        registry=reg,
    )

    # Late 5th-source record with phonetic spelling ("Catherine") + moved address + blood_group extra field
    late_rows = [
        {
            "visit_id": "__KICK_LATE_S5__",
            "source_system": "telehealth",
            "visit_date": "2025-03-01",
            "patient_full_name": "Catherine Brooks",
            "birth_date": "15-Jun-1983",
            "sex": "Female",
            "mobile": "4158214400",
            "home_addr": "88 Howard Ave, San Francisco, CA 94105",
            "policy_no": "BC-XXXX-6677",
            "blood_group": "O+",
        }
    ]

    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.transaction():
            bulk_load_records(conn, [existing_patient, existing_twin], commit=False)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO entities (entity_id, split, canonical_name, canonical_dob, status)
                    VALUES ('__ENT_KICK_KATH__', 'late_batch', 'katherine brooks', DATE '1983-06-15', 'active'),
                           ('__ENT_KICK_KEN__', 'late_batch', 'kenneth brooks', DATE '1983-06-15', 'active');
                    """
                )
                cur.execute(
                    """
                    INSERT INTO record_entity_links (record_id, entity_id, match_score, rule_or_model_version, decision_source)
                    VALUES ('__KICK_EXIST_P1__', '__ENT_KICK_KATH__', 1.0, 'init', 'singleton'),
                           ('__KICK_EXIST_TWIN__', '__ENT_KICK_KEN__', 1.0, 'init', 'singleton');
                    """
                )

            res = link_late_batch(
                conn,
                raw_rows=late_rows,
                artifact=artifact,
                target_split="late_batch",
                batch_id="kickoff_telehealth",
                registry=reg,
                commit=False,
            )
            assert res["linked_existing"] == 1
            assert res["assignments"]["__KICK_LATE_S5__"] == "__ENT_KICK_KATH__"

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT extra_attributes FROM source_records WHERE record_id = '__KICK_LATE_S5__';"
                )
                assert cur.fetchone()[0] == {"blood_group": "O+"}
            raise psycopg.Rollback()
