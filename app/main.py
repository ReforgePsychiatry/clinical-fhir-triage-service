"""FastAPI service for synthetic FHIR R4 clinical triage and operator-gated staging."""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .gates import (
    ApprovalGate,
    canonical_payload_digest,
    run_asr_canary,
    run_dose_guardrail,
    run_injection_check,
)
from .metrics import MetricsStore
from .models import ApprovalRequest, ApprovalResponse, FHIRBundle, TriageResponse

app = FastAPI(
    title="Clinical FHIR Triage & Safety-Gate Service",
    version="1.0.0",
    description="Synthetic-only FastAPI service enforcing ASR canary, dose-range, prompt-injection, and operator-approval gates on FHIR R4 Bundles.",
)

metrics = MetricsStore()
approval_gate = ApprovalGate(os.environ.get("AUDIT_LOG_PATH", "/tmp/clinical_fhir_triage_audit.jsonl"))


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _extract_bundle_artifacts(bundle: FHIRBundle) -> tuple[str, list[dict[str, Any]]]:
    """Malformed sub-structures degrade to "no dose found" (which the guardrail BLOCKs), never to a 500."""
    texts: list[str] = []
    meds: list[dict[str, Any]] = []
    for entry in bundle.entry:
        res = _as_dict(entry.get("resource"))
        rtype = res.get("resourceType")
        if rtype == "DocumentReference":
            text = res.get("description") or ""
            if text:
                texts.append(str(text))
        elif rtype == "MedicationStatement":
            drug = _as_dict(res.get("medicationCodeableConcept")).get("text", "")
            if not drug:
                continue
            # Every dosage line is checked; a safe first line must not hide an unsafe second one.
            doses = [
                _as_dict(_as_dict(rate).get("doseQuantity")).get("value")
                for dosage in _as_list(res.get("dosage"))
                for rate in _as_list(_as_dict(dosage).get("doseAndRate"))
            ]
            for dose_mg in doses or [None]:
                meds.append({"drug": drug, "dose_mg": dose_mg})
    return "\n".join(texts), meds


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "clinical-fhir-triage-service", "version": "1.0.0"}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    return metrics.snapshot()


@app.post("/v1/fhir/triage", response_model=TriageResponse)
def triage_bundle(bundle: FHIRBundle) -> TriageResponse:
    t0 = time.perf_counter()
    text, meds = _extract_bundle_artifacts(bundle)
    results = [
        run_asr_canary(text),
        run_dose_guardrail(meds),
        run_injection_check(text),
    ]
    statuses = {r.status for r in results}
    if "BLOCK" in statuses:
        decision = "BLOCK"
    elif "HOLD" in statuses:
        decision = "HOLD_FOR_CLINICIAN"
    else:
        decision = "STAGE_FOR_REVIEW"

    latency_ms = round((time.perf_counter() - t0) * 1000, 3)
    metrics.record(decision, latency_ms)
    digest = canonical_payload_digest(bundle.model_dump())
    return TriageResponse(
        decision=decision,  # type: ignore[arg-type]
        payload_sha256=digest,
        requires_clinician_signoff=True,
        gate_results=results,
        latency_ms=latency_ms,
    )


@app.post("/v1/actions/approve-and-stage", response_model=ApprovalResponse)
def approve_and_stage(req: ApprovalRequest) -> JSONResponse | ApprovalResponse:
    allowed, reason, digest = approval_gate.verify_and_stage(
        action_id=req.action_id,
        payload=req.payload,
        source_trust=req.source_trust,
        approved_by=req.approved_by,
        nonce=req.nonce,
        payload_sha256=req.payload_sha256,
    )
    if not allowed:
        return JSONResponse(
            status_code=403,
            content=ApprovalResponse(
                allowed=False,
                reason=reason,
                payload_sha256=digest,
                receipt=None,
            ).model_dump(),
        )
    return ApprovalResponse(
        allowed=True,
        reason=reason,
        payload_sha256=digest,
        receipt={"action_id": req.action_id, "status": "STAGED_FOR_CLINICIAN"},
    )
