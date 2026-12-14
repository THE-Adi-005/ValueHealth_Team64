"""Production FastAPI application for Track E Patient Record Matching."""

from __future__ import annotations

import logging
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home_ui() -> str:
    """Interactive Patient Record Matching & Review Queue UI."""
    return """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><title>ValueHealth AI — Track E Patient Matching</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 920px; margin: 2rem auto; padding: 0 1rem; color: #0f172a; background: #f8fafc; }
  h1 { margin-bottom: .25rem; } .sub { color: #475569; margin-bottom: 1.5rem; }
  .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.25rem; margin-bottom: 1.25rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: .75rem; }
  label { font-size: .82rem; font-weight: 600; color: #334155; display: block; margin-bottom: .25rem; }
  input, select { width: 100%; box-sizing: border-box; padding: .5rem; border: 1px solid #cbd5e1; border-radius: 6px; }
  button { margin-top: .9rem; background: #0f172a; color: #fff; border: none; padding: .6rem 1.1rem; border-radius: 6px; cursor: pointer; font-weight: 600; }
  table { width: 100%; border-collapse: collapse; margin-top: .75rem; font-size: .9rem; }
  th, td { border-bottom: 1px solid #e2e8f0; padding: .45rem .5rem; text-align: left; }
  .badge { padding: .15rem .45rem; border-radius: 999px; font-size: .75rem; font-weight: 600; }
  .ok { background: #dcfce7; color: #166534; } .warn { background: #fef3c7; color: #92400e; } .bad { background: #fee2e2; color: #991b1b; }
</style>
</head>
<body>
  <h1>ValueHealth AI — Patient Record Matching</h1>
  <div class="sub">Track E Entity Resolution | <a href="/docs">OpenAPI (/docs)</a> | <a href="/health">/health</a> | <a href="/version">/version</a></div>
  <div class="card">
    <div class="grid">
      <div><label>Name *</label><input id="raw_name" value="Katherine Brooks"></div>
      <div><label>Source</label><select id="source_system"><option>clinic</option><option>lab</option><option>pharmacy</option><option>payer</option></select></div>
      <div><label>Split</label><select id="split"><option>dev</option><option>train</option><option>sealed_test</option></select></div>
      <div><label>DOB</label><input id="raw_dob" placeholder="1983-06-15"></div>
      <div><label>Gender</label><input id="raw_gender" placeholder="F / M / U"></div>
      <div><label>Phone</label><input id="raw_phone" placeholder="5551234567"></div>
      <div><label>Address</label><input id="raw_address" placeholder="10 Oak St, Austin, TX 78701"></div>
      <div><label>Member ID</label><input id="raw_member_id" placeholder="****567890"></div>
    </div>
    <button onclick="runMatch()">Find Likely Matches</button>
  </div>
  <div class="card" id="out">Submit a patient record to inspect blocking candidates, calibrated scores, and review flags.</div>
<script>
async function runMatch() {
  const payload = {
    raw_name: document.getElementById('raw_name').value,
    source_system: document.getElementById('source_system').value,
    split: document.getElementById('split').value,
    raw_dob: document.getElementById('raw_dob').value || null,
    raw_gender: document.getElementById('raw_gender').value || null,
    raw_phone: document.getElementById('raw_phone').value || null,
    raw_address: document.getElementById('raw_address').value || null,
    raw_member_id: document.getElementById('raw_member_id').value || null
  };
  const r = await fetch('/match', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
  const d = await r.json();
  if (!r.ok) { document.getElementById('out').innerHTML = '<b>Error:</b> ' + JSON.stringify(d); return; }
  let rows = d.likely_matches.map(m => `<tr><td>${m.record_id}</td><td>${m.entity_id || '-'}</td><td>${m.source_system}</td><td>${m.full_name_norm || ''}</td><td>${m.dob_norm || ''}</td><td><b>${m.match_score}</b></td><td><span class="badge ${m.vetoed ? 'bad' : (m.review_flagged ? 'warn' : 'ok')}">${m.vetoed ? 'VETOED' : (m.reason_code || 'MATCH')}</span></td></tr>`).join('');
  document.getElementById('out').innerHTML = `<div><b>Normalized:</b> ${JSON.stringify(d.query_normalized)} | <b>Candidates:</b> ${d.candidate_count} | <b>Model:</b> ${d.model_version}</div><table><thead><tr><th>Record</th><th>Entity</th><th>Source</th><th>Name</th><th>DOB</th><th>Score</th><th>Status</th></tr></thead><tbody>${rows || '<tr><td colspan="7">No blocking candidates found</td></tr>'}</tbody></table>`;
}
</script>
</body>
</html>"""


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
