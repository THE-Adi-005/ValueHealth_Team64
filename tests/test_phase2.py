"""Phase 2 tests: domain features, soft vs compound vetoes, anti-chaining clustering, and incremental linking."""

from __future__ import annotations

from datetime import date

import numpy as np
import psycopg

from src.ingestion.adapters import SourceAdapterSpec, build_default_registry
from src.ingestion.loader import bulk_load_records, get_psycopg_dsn
from src.ingestion.normalize import normalize_record
from src.matching.clustering import cluster_greedy_average_linkage
from src.matching.features import FEATURE_INDEX, compute_hard_veto_mask, extract_pair_features
from src.matching.incremental import link_late_batch, persist_split_clusters


def test_features_soft_move_penalty_vs_twin_and_compound_veto() -> None:
    rec_base = normalize_record(
        {
            "record_id": "R_BASE",
            "source_system": "clinic",
            "split": "train",
            "raw_name": "William Robert Carter",
            "raw_dob": "1985-04-12",
            "raw_gender": "M",
            "raw_phone": "555-201-9988",
            "raw_address": "10 Oak St, Austin, TX 78701",
            "raw_member_id": "****123456",
        }
    )
    # True match who moved house + uses nickname Bill + swapped DD/MM in lab + partial ID
    rec_moved = normalize_record(
        {
            "record_id": "R_MOVED",
            "source_system": "lab",
            "split": "train",
            "raw_name": "CARTER, BILL",
            "raw_dob": "04/12/1985",
            "raw_gender": "M",
            "raw_phone": "5552019988",
            "raw_address": "999 Pine Ave, Austin, TX 78701",
            "raw_member_id": "XY-XXXX-3456",
        }
    )
    # Opposite-sex twin at exact same address/DOB/phone
    rec_twin_opp = normalize_record(
        {
            "record_id": "R_TWIN",
            "source_system": "clinic",
            "split": "train",
            "raw_name": "Patricia Carter",
            "raw_dob": "1985-04-12",
            "raw_gender": "F",
            "raw_phone": "555-201-9988",
            "raw_address": "10 Oak St, Austin, TX 78701",
            "raw_member_id": "****998877",
        }
    )

    rec_map = {"R_BASE": rec_base, "R_MOVED": rec_moved, "R_TWIN": rec_twin_opp}
    X = extract_pair_features([("R_BASE", "R_MOVED"), ("R_BASE", "R_TWIN")], rec_map)
    veto = compute_hard_veto_mask(X)

    # Moved patient: NOT vetoed, nickname & swapped DOB & member suffix detected, soft move flag set
    assert not bool(veto[0])
    assert X[0, FEATURE_INDEX["nickname_match"]] == 1.0
    assert X[0, FEATURE_INDEX["dob_dm_swapped"]] == 1.0
    assert X[0, FEATURE_INDEX["house_number_conflict"]] == 1.0
    assert X[0, FEATURE_INDEX["member_id_suffix_match"]] == 1.0

    # Opposite-sex twin: flagged as twin_risk_flag AND caught by compound veto
    assert X[1, FEATURE_INDEX["twin_risk_flag"]] == 1.0
    assert bool(veto[1])


def test_greedy_average_linkage_blocks_chaining_collapse_and_guards_size() -> None:
    nodes = ["A", "B", "C", "D"]
    # Strong pairs (A,B)=0.95, (C,D)=0.95 and noisy bridge (B,C)=0.60; non-candidate pairs = 0.0
    pairs = [("A", "B"), ("B", "C"), ("C", "D")]
    probs = np.array([0.95, 0.60, 0.95])
    veto = np.array([False, False, False])

    labels, _ = cluster_greedy_average_linkage(
        record_ids=nodes,
        pairs=pairs,
        probs=probs,
        veto_mask=veto,
        tau_cand=0.20,
        tau_merge=0.50,
        max_comp_size=150,
        max_cluster_size=20,
    )
    assert labels["A"] == labels["B"]
    assert labels["C"] == labels["D"]
    assert labels["A"] != labels["C"], "Bridge edge (B,C)=0.60 must NOT collapse {A,B} and {C,D}!"

    # Test oversized component guard (6 nodes forming two coherent triangles bridged by weak 0.25 edge)
    chain_nodes = [f"N{i}" for i in range(6)]
    chain_pairs = [
        ("N0", "N1"), ("N1", "N2"), ("N0", "N2"),
        ("N2", "N3"),
        ("N3", "N4"), ("N4", "N5"), ("N3", "N5"),
    ]
    chain_probs = np.array([0.90, 0.90, 0.85, 0.25, 0.90, 0.90, 0.85])
    chain_labels, stats = cluster_greedy_average_linkage(
        record_ids=chain_nodes,
        pairs=chain_pairs,
        probs=chain_probs,
        veto_mask=np.zeros(len(chain_pairs), dtype=bool),
        tau_cand=0.20,
        tau_merge=0.50,
        max_comp_size=3,
        max_cluster_size=3,
    )
    assert stats["oversized_components_split"] == 1
    assert chain_labels["N0"] == chain_labels["N1"] == chain_labels["N2"]
    assert chain_labels["N3"] == chain_labels["N4"] == chain_labels["N5"]
    assert chain_labels["N0"] != chain_labels["N3"]


class _DummyMatchModel:
    """Deterministic stub classifier matching our trained artifact interface for incremental DB test."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        # High match score when phone_exact == 1 or (first_jw > 0.85 and dob_exact == 1)
        scores = np.where((X[:, FEATURE_INDEX["phone_exact"]] == 1.0) | (X[:, FEATURE_INDEX["dob_exact"]] == 1.0), 0.96, 0.05)
        return np.column_stack([1.0 - scores, scores])


class _IdentityCalibrator:
    def transform(self, p: np.ndarray) -> np.ndarray:
        return p


def test_incremental_late_batch_links_source5_to_existing_entity() -> None:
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
    artifact = {
        "model_version": "test-stub-v1",
        "model": _DummyMatchModel(),
        "calibrator": _IdentityCalibrator(),
        "tau_cand": 0.20,
        "tau_merge": 0.55,
        "max_comp_size": 150,
        "max_cluster_size": 20,
    }

    existing_rec = normalize_record(
        {
            "record_id": "__INC_EXIST_1__",
            "source_system": "clinic",
            "split": "late_batch",
            "raw_name": "Elena Alvarez",
            "raw_dob": "1991-09-22",
            "raw_gender": "F",
            "raw_phone": "+1-512-444-8811",
            "raw_address": "77 Cedar Rd, Austin, TX 78702",
        },
        registry=reg,
    )

    late_rows = [
        {
            "record_id": "__INC_LATE_1__",
            "source_system": "telehealth",
            "record_date": "2025-02-01",
            "raw_name": "Elana Alvarez",
            "raw_dob": "1991-09-22",
            "raw_gender": "Female",
            "raw_phone": "5124448811",
            "raw_address": "77 Cedar Road, Austin, TX 78702",
            "blood_group": "A+",
        },
        {
            "record_id": "__INC_LATE_2__",
            "source_system": "telehealth",
            "record_date": "2025-02-01",
            "raw_name": "Marcus Uniqueone",
            "raw_dob": "1972-11-05",
            "raw_gender": "M",
            "raw_phone": "5129990001",
            "raw_address": "800 Lone Star Blvd, Austin, TX 78703",
            "blood_group": "O-",
        },
    ]

    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.transaction():
            bulk_load_records(conn, [existing_rec], commit=False)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO entities (entity_id, split, canonical_name, canonical_dob, status)
                    VALUES ('ENT_EXIST_ALVAREZ', 'late_batch', 'elena alvarez', DATE '1991-09-22', 'active');
                    """
                )
                cur.execute(
                    """
                    INSERT INTO record_entity_links (
                        record_id, entity_id, match_score, rule_or_model_version, decision_source
                    )
                    VALUES ('__INC_EXIST_1__', 'ENT_EXIST_ALVAREZ', 1.0, 'init', 'singleton');
                    """
                )

            res = link_late_batch(
                conn,
                raw_rows=late_rows,
                artifact=artifact,
                target_split="late_batch",
                batch_id="kickoff_s5",
                registry=reg,
                commit=False,
            )
            assert res["linked_existing"] == 1
            assert res["created_new_entities"] == 1
            assert res["assignments"]["__INC_LATE_1__"] == "ENT_EXIST_ALVAREZ"
            assert res["assignments"]["__INC_LATE_2__"] != "ENT_EXIST_ALVAREZ"
            raise psycopg.Rollback()
