"""End-to-end smoke test that exercises the whole stack with no AWS/network.

Trains a model (if needed), then drives the Lambda handler exactly as API
Gateway would across the paths that matter: a healthy prediction, a drifted
input, a malformed request, and an oversized batch. Handy as a final check
before deploying.

    python scripts/smoke_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running as a plain script (python scripts/smoke_test.py).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, model  # noqa: E402
from src.handler import health_handler, predict_handler  # noqa: E402

SAMPLES = [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3},
]

# Millimetres instead of centimetres: should be served but flagged as drifted.
UNIT_ERROR = {k: v * 10 for k, v in SAMPLES[0].items()}


class _Context:
    """Stand-in for the Lambda context object."""

    aws_request_id = "smoke-test-0001"

    def get_remaining_time_in_millis(self) -> int:
        return 30_000


def _invoke(label: str, payload, expected: int) -> bool:
    body = payload if isinstance(payload, str) else json.dumps(payload)
    response = predict_handler({"body": body}, _Context())
    status = response["statusCode"]
    ok = status == expected
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: expected {expected}, got {status}")
    return ok


def main() -> int:
    if not config.MODEL_PATH.exists():
        print("No model artifact found — training one now...")
        result = model.train()
        model.save(result.pipeline)
        print(f"  trained (accuracy={result.accuracy:.3f})\n")

    checks: list[bool] = []

    health = health_handler({}, _Context())
    checks.append(health["statusCode"] == 200)
    print("GET /health ->", health["statusCode"], health["body"], "\n")

    print("Handler behaviour:")
    checks.append(_invoke("valid batch", {"instances": SAMPLES}, 200))
    checks.append(_invoke("drifted input (advisory, still served)", {"instances": [UNIT_ERROR]}, 200))
    checks.append(_invoke("malformed JSON", "{not json", 400))
    checks.append(_invoke("NaN feature", json.dumps(SAMPLES[0]).replace("5.1", "NaN"), 400))
    checks.append(_invoke("boolean feature", {**SAMPLES[0], "sepal_length": True}, 400))
    checks.append(_invoke("oversized batch", {"instances": SAMPLES * 400}, 413))

    print("\nFull prediction response:")
    response = predict_handler({"body": json.dumps({"instances": SAMPLES})}, _Context())
    print(json.dumps(json.loads(response["body"]), indent=2)[:1400])

    drifted = predict_handler({"body": json.dumps({"instances": [UNIT_ERROR]})}, _Context())
    summary = json.loads(drifted["body"])["summary"]
    print(f"\nDrift check on unit-error input -> instances_flagged={summary['instances_flagged']}, "
          f"max_z_score={summary['max_z_score']}")
    checks.append(summary["instances_flagged"] == 1)

    passed = sum(checks)
    print(f"\n{passed}/{len(checks)} smoke checks passed.")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
