"""Pydantic request and response schemas for Track E Patient Matching API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class MatchRequest(BaseModel):
    """Incoming patient record payload for live match lookup."""

    record_id: str | None = Field(default="LIVE_QUERY", min_length=1)
    source_system: str = Field(default="clinic", min_length=1)
    split: Literal["train", "dev", "sealed_test", "late_batch"] = "dev"
    record_date: str | None = None
    raw_name: str = Field(..., min_length=1, description="Patient full name (non-empty)")
    raw_dob: str | None = None
    raw_gender: str | None = None
    raw_phone: str | None = None
    raw_address: str | None = None
    raw_member_id: str | None = None
    extra_attributes: dict[str, Any] = Field(default_factory=dict)
    top_k: int = Field(default=10, ge=1, le=50)


class MatchCandidateOut(BaseModel):
    """Single likely match candidate returned by POST /match."""

    record_id: str
    entity_id: str | None
    source_system: str
    full_name_norm: str | None
    dob_norm: str | None
    match_score: float
    vetoed: bool
    review_flagged: bool
    reason_code: str | None = None


class MatchResponse(BaseModel):
    """Structured response for POST /match."""

    query_normalized: dict[str, Any]
    candidate_count: int
    model_version: str
    likely_matches: list[MatchCandidateOut]


class ReviewResolveRequest(BaseModel):
    """Decision payload to resolve a pending review_queue item."""

    decision: Literal["approved_match", "rejected_match"]
    actor: str = Field(default="reviewer", min_length=1)


class MergeRequest(BaseModel):
    """Request to merge two active entities in one ACID transaction."""

    source_entity_id: str = Field(..., min_length=1)
    target_entity_id: str = Field(..., min_length=1)
    actor: str = Field(default="api", min_length=1)


class UnmergeRequest(BaseModel):
    """Request to split a record out of its current entity cluster."""

    record_id: str = Field(..., min_length=1)
    actor: str = Field(default="api", min_length=1)
