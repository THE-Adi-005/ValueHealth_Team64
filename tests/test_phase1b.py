"""Phase 1B tests: split-isolated blocking, single-record pg_trgm lookup, and exact Pairwise F1 math."""

from __future__ import annotations

import pandas as pd
import psycopg

from src.eval.metrics import evaluate_blocking, evaluate_clustering
from src.ingestion.loader import bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record
from src.matching.blocking import generate_candidate_pairs_for_split, query_single_record_candidates


def test_pairwise_f1_counts_missed_blocking_pairs_as_fn() -> None:
    # Entity E1 has 3 records (3 true pairs), E2 has 1 record -> 3 total true pairs
    truth_df = pd.DataFrame(
        [
            {"record_id": "R1", "true_entity_id": "E1", "split": "dev"},
            {"record_id": "R2", "true_entity_id": "E1", "split": "dev"},
            {"record_id": "R3", "true_entity_id": "E1", "split": "dev"},
            {"record_id": "R4", "true_entity_id": "E2", "split": "dev"},
        ]
    )
    # Suppose blocking missed R3 completely, so R1 & R2 matched and R3 falsely merged with R4
    pred_df = pd.DataFrame(
        [
            {"record_id": "R1", "entity_id": "P1"},
            {"record_id": "R2", "entity_id": "P1"},
            {"record_id": "R3", "entity_id": "P2"},
            {"record_id": "R4", "entity_id": "P2"},
        ]
    )
    res = evaluate_clustering(pred_df, truth_df, split="dev")
    # TP=(R1,R2)=1; FP=(R3,R4)=1; FN=(R1,R3),(R2,R3)=2 -> P=0.5, R=1/3, F1=0.4
    assert res["tp_pairs"] == 1
    assert res["fp_pairs"] == 1
    assert res["fn_pairs"] == 2
    assert abs(res["pairwise_precision"] - 0.5) < 1e-6
    assert abs(res["pairwise_recall"] - (1 / 3)) < 1e-6
    assert abs(res["pairwise_f1"] - 0.4) < 1e-6

    block_eval = evaluate_blocking([("R1", "R2"), ("R3", "R4")], truth_df, split="dev")
    assert block_eval["missed_true_pairs"] == 2
    assert abs(block_eval["blocking_recall"] - (1 / 3)) < 1e-6


def test_cross_split_blocking_isolation_and_single_record_pg_trgm() -> None:
    dsn = get_psycopg_dsn()
    recs = [
        normalize_record(
            {
                "record_id": "__BLK_ISO_TRAIN_1__",
                "source_system": "clinic",
                "split": "train",
                "raw_name": "Zedrick Uniquetest",
                "raw_dob": "1977-03-14",
                "raw_gender": "M",
                "raw_phone": "7778889991",
            }
        ),
        normalize_record(
            {
                "record_id": "__BLK_ISO_DEV_1__",
                "source_system": "clinic",
                "split": "dev",
                "raw_name": "Zedrick Uniquetest",
                "raw_dob": "1977-03-14",
                "raw_gender": "M",
                "raw_phone": "7778889991",
            }
        ),
    ]
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            bulk_load_records(conn, recs, commit=False)

            # Querying train for Zedrick must NOT return __BLK_ISO_DEV_1__
            hits = query_single_record_candidates(conn, recs[0], split="train")
            hit_ids = {h["record_id"] for h in hits}
            assert "__BLK_ISO_DEV_1__" not in hit_ids

            # Also verify trigram query executes cleanly with set_config and finds similar record in same split
            probe = normalize_record(
                {
                    "record_id": "__BLK_PROBE__",
                    "source_system": "clinic",
                    "split": "train",
                    "raw_name": "Zedric Uniquetest",
                }
            )
            trgm_hits = query_single_record_candidates(conn, probe, split="train", trigram_threshold=0.45)
            assert "__BLK_ISO_TRAIN_1__" in {h["record_id"] for h in trgm_hits}
            raise psycopg.Rollback()
