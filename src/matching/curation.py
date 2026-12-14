"""Transactional entity merge, unmerge, and review-queue resolution (ACID + history)."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import psycopg


def merge_entities(
    conn: psycopg.Connection[Any],
    source_entity_id: str,
    target_entity_id: str,
    actor: str = "api",
    action: str = "merge",
    commit: bool = True,
) -> dict[str, Any]:
    """Merge source_entity_id into target_entity_id inside one ACID transaction with history."""
    if source_entity_id == target_entity_id:
        raise ValueError("source_entity_id and target_entity_id must be distinct")

    def _run() -> dict[str, Any]:
        with conn.cursor() as cur:
            # Lock in deterministic order to avoid AB/BA deadlocks under concurrent requests
            pair_sorted = sorted([source_entity_id, target_entity_id])
            cur.execute(
                """
                SELECT entity_id, split, status
                FROM entities
                WHERE entity_id = ANY(%s)
                ORDER BY entity_id
                FOR UPDATE;
                """,
                (pair_sorted,),
            )
            found = {r[0]: (r[1], r[2]) for r in cur.fetchall()}
            if source_entity_id not in found or target_entity_id not in found:
                raise LookupError("One or both entity IDs do not exist")
            if found[source_entity_id][1] != "active" or found[target_entity_id][1] != "active":
                raise ValueError("Both entities must be active to merge")
            if found[source_entity_id][0] != found[target_entity_id][0]:
                raise ValueError("Cannot merge entities across different dataset splits")

            cur.execute(
                "SELECT record_id FROM record_entity_links WHERE entity_id = %s ORDER BY record_id FOR UPDATE;",
                (source_entity_id,),
            )
            moving_records = [r[0] for r in cur.fetchall()]

            if moving_records:
                cur.executemany(
                    """
                    INSERT INTO entity_link_history (record_id, old_entity_id, new_entity_id, action, actor)
                    VALUES (%s, %s, %s, %s, %s);
                    """,
                    [(rid, source_entity_id, target_entity_id, action, actor) for rid in moving_records],
                )
                cur.execute(
                    """
                    UPDATE record_entity_links
                    SET entity_id = %s,
                        decision_source = 'manual_merge',
                        decision_reason = %s,
                        linked_at = NOW()
                    WHERE entity_id = %s;
                    """,
                    (target_entity_id, f"merged_from:{source_entity_id}", source_entity_id),
                )

            cur.execute(
                """
                UPDATE entities
                SET status = 'merged',
                    merged_into_entity_id = %s,
                    updated_at = NOW()
                WHERE entity_id = %s;
                """,
                (target_entity_id, source_entity_id),
            )
            return {
                "merged_source": source_entity_id,
                "target_entity": target_entity_id,
                "moved_records": len(moving_records),
            }

    if commit:
        with conn.transaction():
            return _run()
    return _run()


def unmerge_record(
    conn: psycopg.Connection[Any],
    record_id: str,
    actor: str = "api",
    commit: bool = True,
) -> dict[str, Any]:
    """Split a record out of its current cluster into a new active entity inside one ACID transaction."""

    def _run() -> dict[str, Any]:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT l.entity_id, s.split, s.full_name_norm, s.dob_norm
                FROM record_entity_links l
                JOIN source_records s ON s.record_id = l.record_id
                WHERE l.record_id = %s
                FOR UPDATE OF l;
                """,
                (record_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise LookupError(f"No link found for record_id={record_id}")
            old_eid, split, full_name, dob = row

            cur.execute("SELECT COUNT(*) FROM record_entity_links WHERE entity_id = %s;", (old_eid,))
            cluster_size = int(cur.fetchone()[0])
            if cluster_size <= 1:
                raise ValueError(f"Record {record_id} is already a singleton in {old_eid}")

            new_eid = f"ENT_SPLIT_{uuid4().hex[:10].upper()}"
            cur.execute(
                """
                INSERT INTO entities (entity_id, split, canonical_name, canonical_dob, status)
                VALUES (%s, %s, %s, %s, 'active');
                """,
                (new_eid, split, full_name, dob),
            )
            cur.execute(
                """
                INSERT INTO entity_link_history (record_id, old_entity_id, new_entity_id, action, actor)
                VALUES (%s, %s, %s, 'unmerge', %s);
                """,
                (record_id, old_eid, new_eid, actor),
            )
            cur.execute(
                """
                UPDATE record_entity_links
                SET entity_id = %s,
                    match_score = 1.0,
                    decision_source = 'manual_unmerge',
                    decision_reason = %s,
                    linked_at = NOW()
                WHERE record_id = %s;
                """,
                (new_eid, f"unmerged_from:{old_eid}", record_id),
            )
            return {
                "record_id": record_id,
                "old_entity_id": old_eid,
                "new_entity_id": new_eid,
            }

    if commit:
        with conn.transaction():
            return _run()
    return _run()
