"""End-to-end smoke test that exercises the whole stack with no AWS/network.

Trains a model (if needed), invokes the Lambda handler exactly as API Gateway
would, and prints the result. Handy as a final check before deploying.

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


def main() -> int:
    if not config.MODEL_PATH.exists():
        print("No model artifact found — training one now...")
        result = model.train()
        model.save(result.pipeline)
        print(f"  trained (accuracy={result.accuracy:.3f})\n")

    health = health_handler({}, None)
    print("GET /health ->", health["statusCode"], health["body"])

    event = {"body": json.dumps({"instances": SAMPLES})}
    response = predict_handler(event, None)
    print("POST /predict ->", response["statusCode"])
    print(json.dumps(json.loads(response["body"]), indent=2))

    return 0 if response["statusCode"] == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
