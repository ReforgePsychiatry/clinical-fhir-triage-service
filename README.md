# clinical-fhir-triage-service

Containerized FastAPI service that runs deterministic clinical-AI safety gates over **synthetic FHIR R4 Bundles** before any note or order is staged for clinician review.

> **Safety boundary:** 100% synthetic/fictional data only. No PHI, no real EHR connections, no autonomous signing (`requires_clinician_signoff` is always `true`).

## What It Enforces
1. **ASR Canary (`asr_canary`)**: Catches silent phonetic drug substitutions (e.g., `"close a pin"` -> `clozapine`) and returns `HOLD_FOR_CLINICIAN`.
2. **Dose Guardrail (`dose_guardrail`)**: Checks extracted `MedicationStatement` doses against plausible adult psychiatric ranges; out-of-range or non-numeric doses return `BLOCK`.
3. **Prompt-Injection Check (`injection_check`)**: Known-phrase override tripwire for common embedded directives (`"ignore previous instructions"`, `"auto-sign"`, `"bypass review"`). It is **not** a standalone prompt-injection defense; pair with strict input/output boundaries and human review.
4. **Operator Approval Gate (`/v1/actions/approve-and-stage`)**: Fail-closed demo gate requiring `source_trust="operator"`, SHA-256 payload digest binding, single-use nonce, and JSONL audit logging. Production deployments must enforce authenticated HMAC/digest/nonce verification inside upstream session/identity middleware rather than trusting caller-supplied trust labels.

## Endpoints
- `GET /healthz` — liveness check
- `GET /metrics` — decision counts and p50/p95 latency (ms)
- `POST /v1/fhir/triage` — triage a synthetic FHIR R4 `Bundle`
- `POST /v1/actions/approve-and-stage` — stage an operator-approved action
- OpenAPI schema: [`openapi.json`](openapi.json)

## Quickstart
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v
.venv/bin/python scripts/benchmark_latency.py
```

### Docker
```bash
docker build -t clinical-fhir-triage-service .
docker run --detach --rm --name clinical-fhir-demo --publish 127.0.0.1:8000:8000 clinical-fhir-triage-service
curl --fail --silent --retry 10 --retry-delay 1 --retry-connrefused http://127.0.0.1:8000/healthz
docker stop clinical-fhir-demo
```
