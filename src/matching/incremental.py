"""Incremental late-batch entity linking and ACID persistence to PostgreSQL."""

from __future__ import annotations

from collections import defaultdict
from typing import Any
from uuid import uuid4

import numpy as np
import psycopg

from src.ingestion.adapters import SourceAdapterRegistry, build_default_registry
from src.ingestion.loader import bulk_load_records
from src.ingestion.normalize import normalize_record
from src.matching.blocking import query_single_record_candidates
from src.matching.features import FEATURE_INDEX, compute_hard_veto_mask, ensure_prepped, extract_pair_features
from src.matching.model import score_pairs_with_artifact


def persist_split_clusters(
    conn: psycopg.Connection[Any],
    split: str,
    labels: dict[str, str],
    model_version: str,
    decision_source: str = "auto",
) -> int:
    """Persist resolved entities and record_entity_links for a split inside one ACID transaction."""
    entity_names: dict[str, str | None] = {}
    entity_dobs: dict[str, Any] = {}
    entity_sizes: dict[str, int] = defaultdict(int)

    for eid in labels.values():
        entity_sizes[eid] += 1

    with conn.cursor() as cur:
        cur.execute(
            "SELECT record_id, full_name_norm, dob_norm FROM source_records WHERE split = %s;",
            (split,),
        )
        rec_meta = {r[0]: (r[1], r[2]) for r in cur.fetchall()}

    for rid, eid in labels.items():
        if eid not in entity_names:
            name_v, dob_v = rec_meta.get(rid, (None, None))
            entity_names[eid] = name_v
            entity_dobs[eid] = dob_v

    with conn.transaction():
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO entities (entity_id, split, canonical_name, canonical_dob, status)
                VALUES (%s, %s, %s, %s, 'active')
                ON CONFLICT (entity_id) DO NOTHING;
                """,
                [(eid, split, entity_names[eid], entity_dobs[eid]) for eid in sorted(entity_names)],
            )
            cur.executemany(
                """
                INSERT INTO record_entity_links (
                    record_id, entity_id, match_score, rule_or_model_version, decision_source, decision_reason
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (record_id) DO NOTHING;
                """,
                [
                    (
                        rid,
                        eid,
                        1.0 if entity_sizes[eid] == 1 else 0.90,
                        model_version,
                        "singleton" if entity_sizes[eid] == 1 else decision_source,
                        "initial_batch_clustering",
                    )
                    for rid, eid in sorted(labels.items())
                ],
            )
    return len(labels)


def link_late_batch(
    conn: psycopg.Connection[Any],
    raw_rows: list[dict[str, Any]],
    artifact: dict[str, Any],
    target_split: str = "dev",
    batch_id: str = "late_batch_1",
    registry: SourceAdapterRegistry | None = None,
    tau_review_low: float = 0.35,
    tau_review_high: float = 0.70,
    commit: bool = True,
) -> dict[str, Any]:
    """Ingest and link a late batch of records incrementally against existing entities without full rerun."""
    reg = registry or build_default_registry()
    norm_records = [
        normalize_record(row, registry=reg, split=target_split, batch_id=batch_id) for row in raw_rows
    ]
    if not norm_records:
        return {"inserted": 0, "linked_existing": 0, "created_new_entities": 0, "review_queued": 0, "assignments": {}}

    tau_merge = float(artifact["tau_merge"])
    max_cluster_size = int(artifact["max_cluster_size"])
    model_version = str(artifact["model_version"])

    assignments: dict[str, str] = {}
    linked_existing = 0
    created_new = 0
    review_queued = 0

    def _run_in_tx() -> None:
        nonlocal linked_existing, created_new, review_queued
        inserted = bulk_load_records(conn, norm_records, commit=False)

        for rec in norm_records:
            rid = rec["record_id"]
            # Query indexed blocking candidates inside target_split (already includes earlier records + prior batch rows)
            candidates = query_single_record_candidates(conn, rec, split=target_split)

            if not candidates:
                new_eid = f"ENT_LATE_{uuid4().hex[:10].upper()}"
                _insert_new_entity_and_link(conn, rec, target_split, new_eid, model_version)
                assignments[rid] = new_eid
                created_new += 1
                continue

            rec_map = {rid: ensure_prepped(rec)}
            cand_ids: list[str] = []
            for c in candidates:
                cid = c["record_id"]
                cand_ids.append(cid)
                rec_map[cid] = ensure_prepped(c)

            pairs = [(rid, cid) if rid < cid else (cid, rid) for cid in cand_ids]
            X, probs, veto_mask = score_pairs_with_artifact(artifact, pairs, rec_map)

            # Look up active entities for candidate records
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT l.record_id, l.entity_id
                    FROM record_entity_links l
                    JOIN entities e ON e.entity_id = l.entity_id
                    WHERE l.record_id = ANY(%s) AND e.status = 'active';
                    """,
                    (cand_ids,),
                )
                link_rows = cur.fetchall()

            cand_to_eid = {r_id: e_id for r_id, e_id in link_rows}
            eid_scores: dict[str, list[float]] = defaultdict(list)
            eid_vetoed: set[str] = set()
            eid_best_pair: dict[str, tuple[str, float]] = {}

            for idx, (pair, p_val, veto) in enumerate(zip(pairs, probs, veto_mask)):
                other_id = pair[1] if pair[0] == rid else pair[0]
                eid = cand_to_eid.get(other_id)
                p = float(p_val)

                # Queue borderline or twin-risk/conflicted pairs for human review
                twin_flag = float(X[idx, FEATURE_INDEX["twin_risk_flag"]]) == 1.0
                g_conf = float(X[idx, FEATURE_INDEX["gender_conflict"]]) == 1.0
                if (tau_review_low <= p <= tau_review_high) or (p >= 0.55 and (twin_flag or veto)):
                    reason_code = (
                        "POSSIBLE_TWIN_OR_GENDER_CONFLICT" if (twin_flag or g_conf or veto) else "BORDERLINE_MATCH_SCORE"
                    )
                    r1, r2 = (rid, other_id) if rid < other_id else (other_id, rid)
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO review_queue (split, record_id_1, record_id_2, match_score, reason_code, reason_detail)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            ON CONFLICT (record_id_1, record_id_2) DO NOTHING;
                            """,
                            (
                                target_split,
                                r1,
                                r2,
                                min(1.0, max(0.0, p)),
                                reason_code,
                                f"Incremental match p={p:.3f} (twin_flag={twin_flag}, veto={bool(veto)})",
                            ),
                        )
                        review_queued += cur.rowcount or 0

                if eid is None:
                    continue
                if veto:
                    eid_vetoed.add(eid)
                    continue
                eid_scores[eid].append(p)
                if eid not in eid_best_pair or p > eid_best_pair[eid][1]:
                    eid_best_pair[eid] = (other_id, p)

            # Evaluate average-linkage gain against FULL active entity size (non-blocked members count as 0.0)
            best_eid: str | None = None
            best_avg = -1.0
            if eid_scores:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT entity_id, COUNT(*)
                        FROM record_entity_links
                        WHERE entity_id = ANY(%s)
                        GROUP BY entity_id;
                        """,
                        (list(eid_scores.keys()),),
                    )
                    entity_sizes = {e_id: int(cnt) for e_id, cnt in cur.fetchall()}

                for eid, plist in eid_scores.items():
                    if eid in eid_vetoed:
                        continue
                    sz = entity_sizes.get(eid, len(plist))
                    if sz + 1 > max_cluster_size:
                        continue
                    avg_score = sum(plist) / float(max(1, sz))
                    if avg_score >= tau_merge and avg_score > best_avg:
                        best_avg = avg_score
                        best_eid = eid

            if best_eid is not None:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO record_entity_links (
                            record_id, entity_id, match_score, rule_or_model_version, decision_source, decision_reason
                        )
                        VALUES (%s, %s, %s, %s, 'auto', %s)
                        ON CONFLICT (record_id) DO NOTHING;
                        """,
                        (
                            rid,
                            best_eid,
                            min(1.0, max(0.0, best_avg)),
                            model_version,
                            f"incremental_avg_link={best_avg:.3f}",
                        ),
                    )
                assignments[rid] = best_eid
                linked_existing += 1
            else:
                new_eid = f"ENT_LATE_{uuid4().hex[:10].upper()}"
                _insert_new_entity_and_link(conn, rec, target_split, new_eid, model_version)
                assignments[rid] = new_eid
                created_new += 1

    if commit:
        with conn.transaction():
            _run_in_tx()
    else:
        _run_in_tx()

    return {
        "inserted": len(norm_records),
        "linked_existing": linked_existing,
        "created_new_entities": created_new,
        "review_queued": review_queued,
        "assignments": assignments,
    }


def _insert_new_entity_and_link(
    conn: psycopg.Connection[Any],
    rec: dict[str, Any],
    split: str,
    entity_id: str,
    model_version: str,
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO entities (entity_id, split, canonical_name, canonical_dob, status)
            VALUES (%s, %s, %s, %s, 'active')
            ON CONFLICT (entity_id) DO NOTHING;
            """,
            (entity_id, split, rec.get("full_name_norm"), rec.get("dob_norm")),
        )
        cur.execute(
            """
            INSERT INTO record_entity_links (
                record_id, entity_id, match_score, rule_or_model_version, decision_source, decision_reason
            )
            VALUES (%s, %s, 1.0, %s, 'singleton', 'no_qualifying_existing_entity')
            ON CONFLICT (record_id) DO NOTHING;
            """,
            (rec["record_id"], entity_id, model_version),
        )
