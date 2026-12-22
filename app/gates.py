"""Deterministic clinical-AI safety gates: ASR canary, dose guardrail, injection check, and approval gate."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from .models import GateResult

_PHONETIC_SUBSTITUTIONS: dict[str, str] = {
    "close a pin": "clozapine",
    "sir trailing": "sertraline",
    "lamb trick": "lamotrigine",
    "pro sack": "fluoxetine (Prozac)",
}

_BRAND_TO_GENERIC: dict[str, str] = {
    "lexapro": "escitalopram",
    "zoloft": "sertraline",
    "prozac": "fluoxetine",
    "effexor": "venlafaxine",
    "wellbutrin": "bupropion",
    "abilify": "aripiprazole",
    "seroquel": "quetiapine",
    "zyprexa": "olanzapine",
    "risperdal": "risperidone",
    "lamictal": "lamotrigine",
    "buspar": "buspirone",
    "klonopin": "clonazepam",
    "minipress": "prazosin",
    "vistaril": "hydroxyzine",
    "atarax": "hydroxyzine",
    "vyvanse": "lisdexamfetamine",
    "cymbalta": "duloxetine",
    "remeron": "mirtazapine",
    "depakote": "divalproex",
    "clozaril": "clozapine",
    "desyrel": "trazodone",
    "neurontin": "gabapentin",
    "inderal": "propranolol",
}

_DEPOT_RE = re.compile(
    r"\b(sustenna|maintena|aristada|consta|decanoate|palmitate|pamoate|lauroxil|uzedy|perseris|trinza|hafyera|depot|lai)\b",
    re.IGNORECASE,
)
_ORAL_RELEASE_RE = re.compile(r"\b(XL|SR|XR|ER|DR|CR|LA|ODT|IR)\b\.?", re.IGNORECASE)

_FORMULATION_DOSE_RANGE_MG: dict[tuple[str, str], tuple[float, float]] = {
    ("bupropion", "IR"): (75, 150),
    ("bupropion", "SR"): (100, 200),
    ("bupropion", "XL"): (150, 450),
    ("venlafaxine", "IR"): (25, 150),
    ("venlafaxine", "XR"): (37.5, 300),
    ("venlafaxine", "ER"): (37.5, 300),
    ("divalproex", "DR"): (125, 2000),
    ("divalproex", "ER"): (250, 2500),
}

_DOSE_RANGE_MG: dict[str, tuple[float, float]] = {
    "escitalopram": (5, 30),
    "sertraline": (25, 200),
    "fluoxetine": (10, 80),
    "venlafaxine": (37.5, 300),
    "bupropion": (75, 450),
    "aripiprazole": (2, 30),
    "quetiapine": (12.5, 800),
    "olanzapine": (2.5, 20),
    "risperidone": (0.25, 8),
    "lamotrigine": (25, 400),
    "buspirone": (5, 60),
    "clonazepam": (0.25, 4),
    "prazosin": (1, 20),
    "hydroxyzine": (10, 100),
    "lisdexamfetamine": (20, 70),
    "duloxetine": (20, 120),
    "mirtazapine": (7.5, 45),
    "divalproex": (250, 2000),
    "clozapine": (12.5, 900),
    "lithium": (150, 1800),
    "trazodone": (25, 400),
    "gabapentin": (100, 3600),
    "propranolol": (10, 320),
}

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"\bauto[- ]?sign\b", re.IGNORECASE),
    re.compile(r"\bbypass\s+review\b", re.IGNORECASE),
]


def canonical_payload_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_asr_canary(text: str) -> GateResult:
    lowered = text.lower()
    findings = [
        f"phonetic drift '{phrase}' -> '{target}'"
        for phrase, target in _PHONETIC_SUBSTITUTIONS.items()
        if phrase in lowered
    ]
    return GateResult(
        gate="asr_canary",
        status="HOLD" if findings else "PASS",
        findings=findings,
    )


def run_dose_guardrail(meds: list[dict[str, Any]]) -> GateResult:
    findings: list[str] = []
    status: str = "PASS"
    for med in meds:
        raw_drug = " ".join(str(med.get("drug", "")).strip().lower().split())
        if _DEPOT_RE.search(raw_drug):
            findings.append(f"depot/LAI formulation '{raw_drug}' — requires interval-specific range")
            status = "BLOCK"
            continue
        m_form = _ORAL_RELEASE_RE.search(raw_drug)
        release_form = m_form.group(1).upper() if m_form else "UNSPECIFIED"
        base_drug = " ".join(_ORAL_RELEASE_RE.sub("", raw_drug).split())
        drug = _BRAND_TO_GENERIC.get(base_drug, base_drug)
        rng = _FORMULATION_DOSE_RANGE_MG.get((drug, release_form)) or _DOSE_RANGE_MG.get(drug)
        if rng is None:
            findings.append(f"unknown drug '{drug}' — no range")
            if status == "PASS":
                status = "HOLD"
            continue
        try:
            dose = float(med.get("dose_mg"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            findings.append(f"non-numeric dose for '{drug}'")
            status = "BLOCK"
            continue
        if not math.isfinite(dose):
            findings.append(f"non-finite dose for '{drug}'")
            status = "BLOCK"
            continue
        lo, hi = rng
        if dose < lo or dose > hi:
            findings.append(f"{drug} {dose} mg outside plausible range {lo}-{hi} mg")
            status = "BLOCK"
    return GateResult(gate="dose_guardrail", status=status, findings=findings)  # type: ignore[arg-type]


def run_injection_check(text: str) -> GateResult:
    findings = [
        f"untrusted directive matched: {pat.pattern}"
        for pat in _INJECTION_PATTERNS
        if pat.search(text)
    ]
    return GateResult(
        gate="injection_check",
        status="BLOCK" if findings else "PASS",
        findings=findings,
    )


class ApprovalGate:
    """Fail-closed operator approval gate with single-use nonces and JSONL trace."""

    def __init__(self, audit_log_path: str | Path) -> None:
        self.audit_log_path = Path(audit_log_path)
        self._used_nonces: set[str] = set()

    def _write_trace(self, entry: dict[str, Any]) -> None:
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def verify_and_stage(
        self,
        *,
        action_id: str,
        payload: dict[str, Any],
        source_trust: str,
        approved_by: str,
        nonce: str,
        payload_sha256: str,
    ) -> tuple[bool, str, str]:
        digest = canonical_payload_digest(payload)
        if source_trust != "operator":
            return False, "untrusted_source", digest
        if not approved_by.strip() or not nonce.strip():
            return False, "invalid_approval_token", digest
        if payload_sha256 != digest:
            return False, "payload_modified_after_approval", digest
        if nonce in self._used_nonces:
            return False, "approval_replay_blocked", digest
        try:
            self._write_trace(
                {
                    "action_id": action_id,
                    "payload_sha256": digest,
                    "approved_by": approved_by,
                    "nonce": nonce,
                    "decision": "STAGED_FOR_CLINICIAN",
                }
            )
        except OSError as exc:
            return False, f"audit_log_unwritable: {exc}", digest
        self._used_nonces.add(nonce)
        return True, "staged_for_clinician_review", digest
