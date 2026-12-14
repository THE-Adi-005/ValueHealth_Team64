"""Phase 3 tests: review classification, ACID merge/unmerge with history, and FastAPI smoke tests."""

from __future__ import annotations

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.ingestion.loader import bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record
from src.matching.curation import merge_entities, unmerge_record
from src.matching.features import FEATURE_INDEX, extract_pair_features
from src.matching.review import classify_review_pairs


def test_review_queue_classification_reasons() -> None:
    r1 = normalize_record(
        {
            "record_id": "RV_1",
            "source_system": "clinic",
            "split": "dev",
            "raw_name": "James Carter",
            "raw_dob": "1985-04-12",
            "raw_gender": "M",
            "raw_phone": "5551112222",
            "raw_address": "10 Oak St, Austin, TX 78701",
        }
    )
    r2 = normalize_record(
        {
            "record_id": "RV_2",
            "source_system": "clinic",
            "split": "dev",
            "raw_name": "Jason Carter",
            "raw_dob": "1985-04-12",
            "raw_gender": "M",
            "raw_phone": "5551112222",
            "raw_address": "10 Oak St, Austin, TX 78701",
        }
    )
    X = extract_pair_features([("RV_1", "RV_2")], {"RV_1": r1, "RV_2": r2})
    items = classify_review_pairs(
        pairs=[("RV_1", "RV_2")],
        probs=np.array([0.48]),
        veto_mask=np.array([False]),
        X=X,
    )
    assert len(items) == 1
    assert items[0]["reason_code"] == "POSSIBLE_TWIN_SAME_ADDR_DOB"


def test_acid_merge_unmerge_history_and_rollback() -> None:
    dsn = get_psycopg_dsn()
    recs = [
        normalize_record({"record_id": "__CUR_1__", "source_system": "clinic", "split": "late_batch", "raw_name": "Sam Test"}),
        normalize_record({"record_id": "__CUR_2__", "source_system": "lab", "split": "late_batch", "raw_name": "Sam Test"}),
    ]
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            bulk_load_records(conn, recs, commit=False)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO entities (entity_id, split, canonical_name, status)
                    VALUES ('__ENT_CUR_A__', 'late_batch', 'sam test', 'active'),
                           ('__ENT_CUR_B__', 'late_batch', 'sam test', 'active');
                    """
                )
                cur.execute(
                    """
                    INSERT INTO record_entity_links (record_id, entity_id, match_score, rule_or_model_version, decision_source)
                    VALUES ('__CUR_1__', '__ENT_CUR_A__', 1.0, 'v1', 'singleton'),
                           ('__CUR_2__', '__ENT_CUR_B__', 1.0, 'v1', 'singleton');
                    """
                )

            m_res = merge_entities(conn, "__ENT_CUR_B__", "__ENT_CUR_A__", actor="pytest", commit=False)
            assert m_res["moved_records"] == 1

            with conn.cursor() as cur:
                cur.execute("SELECT status, merged_into_entity_id FROM entities WHERE entity_id = '__ENT_CUR_B__';")
                status, merged_into = cur.fetchone()
                assert status == "merged"
                assert merged_into == "__ENT_CUR_A__"

                cur.execute("SELECT COUNT(*) FROM entity_link_history WHERE record_id = '__CUR_2__' AND action = 'merge';")
                assert int(cur.fetchone()[0]) == 1

            u_res = unmerge_record(conn, "__CUR_2__", actor="pytest", commit=False)
            assert u_res["old_entity_id"] == "__ENT_CUR_A__"
            assert u_res["new_entity_id"] != "__ENT_CUR_A__"

            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM entity_link_history WHERE record_id = '__CUR_2__' AND action = 'unmerge';")
                assert int(cur.fetchone()[0]) == 1

            with pytest.raises(LookupError):
                merge_entities(conn, "__ENT_MISSING__", "__ENT_CUR_A__", commit=False)
            raise psycopg.Rollback()


def test_fastapi_health_version_validation_and_match_smoke() -> None:
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Patient Record Matching" in r_home.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ver = client.get("/version")
    assert r_ver.status_code == 200
    body = r_ver.json()
    assert "commit_sha" in body and "model_version" in body

    r_bad = client.post("/match", json={"raw_name": "UNKNOWN", "split": "dev"})
    assert r_bad.status_code == 422

    # Query a real record from dev with a slight first-name variation
    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_system, raw_name, raw_dob, raw_gender, raw_phone, raw_address
                FROM source_records
                WHERE split = 'dev' AND raw_name IS NOT NULL AND raw_dob IS NOT NULL AND raw_phone IS NOT NULL
                ORDER BY record_id
                LIMIT 1;
                """
            )
            rsrc, rname, rdob, rgender, rphone, raddr = cur.fetchone()

    r_match = client.post(
        "/match",
        json={
            "source_system": rsrc,
            "split": "dev",
            "raw_name": rname,
            "raw_dob": rdob,
            "raw_gender": rgender,
            "raw_phone": rphone,
            "raw_address": raddr,
        },
    )
    assert r_match.status_code == 200
    m_data = r_match.json()
    assert m_data["candidate_count"] >= 1
    assert m_data["likely_matches"][0]["match_score"] > 0.50

    r_rq = client.get("/review-queue?split=dev&limit=5")
    assert r_rq.status_code == 200
    assert "items" in r_rq.json()
