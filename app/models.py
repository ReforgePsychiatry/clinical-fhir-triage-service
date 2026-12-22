"""Pydantic v2 schemas for synthetic FHIR R4 triage and operator-gated staging."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FHIRBundle(BaseModel):
    resourceType: Literal["Bundle"]
    type: str = "collection"
    entry: list[dict[str, Any]] = Field(default_factory=list)


class GateResult(BaseModel):
    gate: str
    status: Literal["PASS", "HOLD", "BLOCK"]
    findings: list[str] = Field(default_factory=list)


class TriageResponse(BaseModel):
    decision: Literal["STAGE_FOR_REVIEW", "HOLD_FOR_CLINICIAN", "BLOCK"]
    payload_sha256: str
    requires_clinician_signoff: bool = True
    gate_results: list[GateResult]
    latency_ms: float


class ApprovalRequest(BaseModel):
    action_id: str
    payload: dict[str, Any]
    source_trust: str = "operator"
    approved_by: str
    nonce: str
    payload_sha256: str


class ApprovalResponse(BaseModel):
    allowed: bool
    reason: str
    payload_sha256: str
    receipt: dict[str, Any] | None = None
