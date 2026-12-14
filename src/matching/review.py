"""Uncertainty review queue classification and PostgreSQL persistence."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import psycopg

from src.matching.features import FEATURE_INDEX


def classify_review_pairs(
    pairs: list[tuple[str, str]],
    probs: np.ndarray,
    veto_mask: np.ndarray,
    X: np.ndarray,
    tau_review_low: float = 0.35,
    tau_review_high: float = 0.70,
) -> list[dict[str, Any]]:
    """Select uncertain or conflicted pairs and assign deterministic human-readable reasons."""
    items: list[dict[str, Any]] = []
    idx_twin = FEATURE_INDEX["twin_risk_flag"]
    idx_gconf = FEATURE_INDEX["gender_conflict"]
    idx_fjw = FEATURE_INDEX["first_jw"]
    idx_ljw = FEATURE_INDEX["last_jw"]
    idx_dob = FEATURE_INDEX["dob_exact"]
    idx_phone = FEATURE_INDEX["phone_exact"]
    idx_hconf = FEATURE_INDEX["house_number_conflict"]
    idx_mconf = FEATURE_INDEX["member_id_conflict"]
    idx_nconf = FEATURE_INDEX["num_conflicting_fields"]
    idx_tset = FEATURE_INDEX["full_token_set"]

    for i, ((r1, r2), p_val, veto) in enumerate(zip(pairs, probs, veto_mask)):
        p = float(p_val)
        row = X[i]
        twin_flag = row[idx_twin] == 1.0
        g_conf = row[idx_gconf] == 1.0
        n_conf = int(row[idx_nconf])
        full_tset = float(row[idx_tset])

        reason_code: str | None = None
        if twin_flag and (0.20 <= p <= 0.85):
            reason_code = "POSSIBLE_TWIN_SAME_ADDR_DOB"
        elif bool(veto) and p >= 0.20:
            reason_code = "COMPOUND_GENDER_CONTRADICTION"
        elif tau_review_low <= p <= tau_review_high:
            if g_conf or row[idx_mconf] == 1.0 or n_conf >= 1:
                reason_code = "BORDERLINE_SOFT_CONFLICT"
            else:
                reason_code = "BORDERLINE_UNCERTAIN_MATCH"

        if reason_code is None:
            continue

        a, b = (r1, r2) if r1 < r2 else (r2, r1)
        detail = (
            f"p={p:.3f}; first_jw={row[idx_fjw]:.2f}; last_jw={row[idx_ljw]:.2f}; "
            f"dob_eq={int(row[idx_dob])}; phone_eq={int(row[idx_phone])}; "
            f"hno_conf={int(row[idx_hconf])}; g_conf={int(g_conf)}; veto={bool(veto)}"
        )
        items.append(
            {
                "record_id_1": a,
                "record_id_2": b,
                "match_score": min(1.0, max(0.0, p)),
                "reason_code": reason_code,
                "reason_detail": detail,
            }
        )
    return items


def populate_review_queue(
    conn: psycopg.Connection[Any],
    split: str,
    review_items: list[dict[str, Any]],
    commit: bool = True,
) -> dict[str, Any]:
    """Insert review items idempotently into review_queue and return counts by reason_code."""
    if not review_items:
        return {"inserted": 0, "total_flagged": 0, "by_reason": {}}

    rows = [
        (
            split,
            item["record_id_1"],
            item["record_id_2"],
            item["match_score"],
            item["reason_code"],
            item["reason_detail"],
        )
        for item in review_items
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO review_queue (split, record_id_1, record_id_2, match_score, reason_code, reason_detail)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (record_id_1, record_id_2) DO NOTHING;
            """,
            rows,
        )
    if commit:
        conn.commit()

    reason_counts = dict(Counter(item["reason_code"] for item in review_items))
    return {
        "total_flagged": len(review_items),
        "by_reason": reason_counts,
    }
