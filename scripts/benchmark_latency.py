"""Run 200 synthetic POST /v1/fhir/triage calls and report throughput & latency."""

import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402


def main() -> int:
    bundle = json.loads((ROOT / "examples" / "synthetic_fhir_bundle_clean.json").read_text())
    client = TestClient(app)
    latencies: list[float] = []
    t_start = time.perf_counter()
    n = 200
    for _ in range(n):
        t0 = time.perf_counter()
        resp = client.post("/v1/fhir/triage", json=bundle)
        assert resp.status_code == 200
        latencies.append((time.perf_counter() - t0) * 1000)
    elapsed = time.perf_counter() - t_start
    latencies.sort()
    p50 = latencies[n // 2]
    p95 = latencies[int(n * 0.95)]
    p99 = latencies[int(n * 0.99)]
    print(f"n={n} | throughput={n / elapsed:.1f} req/s | p50={p50:.2f}ms | p95={p95:.2f}ms | p99={p99:.2f}ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
