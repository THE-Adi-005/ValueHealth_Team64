"""Production FastAPI application for Track E Patient Record Matching."""

from __future__ import annotations

import logging
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import psycopg
from fastapi import FastAPI, HTTPException, Query

from src.api.schemas import (
    MatchCandidateOut,
    MatchRequest,
    MatchResponse,
    MergeRequest,
    ReviewResolveRequest,
    UnmergeRequest,
)
from src.config import get_settings
from src.ingestion.adapters import build_default_registry
from src.ingestion.loader import get_psycopg_dsn
from src.ingestion.normalize import normalize_record
from src.matching.blocking import query_single_record_candidates
from src.matching.curation import merge_entities, unmerge_record
from src.matching.features import FEATURE_INDEX, ensure_prepped
from src.matching.model import load_model_artifact, score_pairs_with_artifact

logger = logging.getLogger("valuehealth_er_api")

app = FastAPI(
    title="ValueHealth AI — Track E Patient Record Matching API",
    version="1.0.0",
    description="Entity resolution lookup, uncertainty review queue, and ACID entity curation.",
)


@lru_cache(maxsize=1)
def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


@lru_cache(maxsize=1)
def _get_artifact() -> dict[str, Any] | None:
    model_path = Path("models/matcher_v1.joblib")
    if not model_path.exists():
        return None
    return load_model_artifact(model_path)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Verify live PostgreSQL database connectivity."""
    try:
        with psycopg.connect(get_psycopg_dsn(), connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
                cur.fetchone()
        return {"status": "ok", "db": "connected"}
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail=f"database unavailable: {exc}") from exc


@app.get("/version")
def version_info() -> dict[str, str]:
    """Return current Git commit SHA, model version, and schema version."""
    settings = get_settings()
    artifact = _get_artifact()
    model_ver = str(artifact["model_version"]) if artifact else settings.model_version
    return {
        "commit_sha": _get_git_sha(),
        "model_version": model_ver,
        "schema_version": settings.schema_version,
    }


@app.post("/match", response_model=MatchResponse)
def match_patient_record(payload: MatchRequest) -> MatchResponse:
    """Normalize an incoming record, query indexed Postgres blocks, and return scored likely matches."""
    settings = get_settings()
    registry = build_default_registry()
    raw_row = payload.model_dump()
    raw_row.update(payload.extra_attributes or {})
    norm = normalize_record(raw_row, registry=registry, split=payload.split, batch_id="live_api")
    if not norm.get("full_name_norm"):
        raise HTTPException(status_code=422, detail="raw_name cannot be blank or placeholder after normalization")

    artifact = _get_artifact()
    if artifact is None:
        raise HTTPException(status_code=503, detail="Trained model artifact models/matcher_v1.joblib not found")

    with psycopg.connect(get_psycopg_dsn()) as conn:
        candidates = query_single_record_candidates(conn, norm, split=payload.split)
        if not candidates:
            return MatchResponse(
                query_normalized={
                    "full_name_norm": norm["full_name_norm"],
                    "dob_norm": str(norm["dob_norm"]) if norm["dob_norm"] else None,
                    "gender_norm": norm["gender_norm"],
                    "phone_norm": norm["phone_norm"],
                    "postal_code": norm["postal_code"],
                },
                candidate_count=0,
                model_version=str(artifact["model_version"]),
                likely_matches=[],
            )

        rec_map = {norm["record_id"]: ensure_prepped(norm)}
        cand_ids: list[str] = []
        cand_by_id: dict[str, dict[str, Any]] = {}
        for c in candidates:
            cid = c["record_id"]
            cand_ids.append(cid)
            cand_by_id[cid] = c
            rec_map[cid] = ensure_prepped(c)

        pairs = [(norm["record_id"], cid) for cid in cand_ids]
        X, probs, veto_mask = score_pairs_with_artifact(artifact, pairs, rec_map)

        with conn.cursor() as cur:
            cur.execute(
                "SELECT record_id, entity_id FROM record_entity_links WHERE record_id = ANY(%s);",
                (cand_ids,),
            )
            eid_map = dict(cur.fetchall())

    scored_rows: list[MatchCandidateOut] = []
    for idx, (cid, p_val, veto) in enumerate(zip(cand_ids, probs, veto_mask)):
        p = float(p_val)
        c = cand_by_id[cid]
        twin_flag = float(X[idx, FEATURE_INDEX["twin_risk_flag"]]) == 1.0
        review_flag = (settings.tau_review_low <= p <= settings.tau_review_high) or (
            p >= 0.55 and (twin_flag or bool(veto))
        )
        reason = None
        if twin_flag and p >= 0.25:
            reason = "POSSIBLE_TWIN_SAME_ADDR_DOB"
        elif bool(veto):
            reason = "COMPOUND_GENDER_CONTRADICTION"
        elif settings.tau_review_low <= p <= settings.tau_review_high:
            reason = "BORDERLINE_MATCH_SCORE"

        scored_rows.append(
            MatchCandidateOut(
                record_id=cid,
                entity_id=eid_map.get(cid),
                source_system=c["source_system"],
                full_name_norm=c["full_name_norm"],
                dob_norm=str(c["dob_norm"]) if c["dob_norm"] else None,
                match_score=round(p, 4),
                vetoed=bool(veto),
                review_flagged=review_flag,
                reason_code=reason,
            )
        )

    scored_rows.sort(key=lambda r: (not r.vetoed, r.match_score), reverse=True)
    return MatchResponse(
        query_normalized={
            "full_name_norm": norm["full_name_norm"],
            "dob_norm": str(norm["dob_norm"]) if norm["dob_norm"] else None,
            "gender_norm": norm["gender_norm"],
            "phone_norm": norm["phone_norm"],
            "postal_code": norm["postal_code"],
        },
        candidate_count=len(scored_rows),
        model_version=str(artifact["model_version"]),
        likely_matches=scored_rows[: payload.top_k],
    )


@app.get("/review-queue")
def list_review_queue(
    split: str = Query(default="dev"),
    status: str = Query(default="pending"),
    limit: int = Query(default=25, ge=1, le=200),
) -> dict[str, Any]:
    """List pairs routed to the human review queue."""
    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT review_id, split, record_id_1, record_id_2, match_score, reason_code, reason_detail, status, created_at
                FROM review_queue
                WHERE split = %s AND status = %s
                ORDER BY match_score DESC, review_id ASC
                LIMIT %s;
                """,
                (split, status, limit),
            )
            rows = cur.fetchall()

    items = [
        {
            "review_id": r[0],
            "split": r[1],
            "record_id_1": r[2],
            "record_id_2": r[3],
            "match_score": r[4],
            "reason_code": r[5],
            "reason_detail": r[6],
            "status": r[7],
            "created_at": r[8].isoformat() if r[8] else None,
        }
        for r in rows
    ]
    return {"count": len(items), "items": items}


@app.post("/review-queue/{review_id}/resolve")
def resolve_review_item(review_id: int, payload: ReviewResolveRequest) -> dict[str, Any]:
    """Resolve a review_queue item and merge entities transactionally when approved."""
    with psycopg.connect(get_psycopg_dsn()) as conn:
        with conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT record_id_1, record_id_2, status
                    FROM review_queue
                    WHERE review_id = %s
                    FOR UPDATE;
                    """,
                    (review_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail=f"review_id={review_id} not found")
                r1, r2, cur_status = row
                if cur_status != "pending":
                    raise HTTPException(status_code=409, detail=f"review_id={review_id} already {cur_status}")

                merged_info = None
                if payload.decision == "approved_match":
                    cur.execute(
                        "SELECT record_id, entity_id FROM record_entity_links WHERE record_id = ANY(%s);",
                        ([r1, r2],),
                    )
                    links = dict(cur.fetchall())
                    e1, e2 = links.get(r1), links.get(r2)
                    if e1 and e2 and e1 != e2:
                        merged_info = merge_entities(
                            conn, source_entity_id=e2, target_entity_id=e1, actor=payload.actor, action="review_approve", commit=False
                        )

                cur.execute(
                    """
                    UPDATE review_queue
                    SET status = %s, resolved_at = NOW()
                    WHERE review_id = %s;
                    """,
                    (payload.decision, review_id),
                )
    return {"review_id": review_id, "decision": payload.decision, "merge_result": merged_info}


@app.post("/entities/merge")
def api_merge_entities(payload: MergeRequest) -> dict[str, Any]:
    """Merge two active entities in one ACID transaction preserving history."""
    with psycopg.connect(get_psycopg_dsn()) as conn:
        try:
            return merge_entities(conn, payload.source_entity_id, payload.target_entity_id, actor=payload.actor)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/entities/unmerge")
def api_unmerge_record(payload: UnmergeRequest) -> dict[str, Any]:
    """Split a record out of its current cluster into a new active entity in one ACID transaction."""
    with psycopg.connect(get_psycopg_dsn()) as conn:
        try:
            return unmerge_record(conn, payload.record_id, actor=payload.actor)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
