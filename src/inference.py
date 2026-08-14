"""Inference layer: validation, prediction, drift, and confidence reporting.

This module is transport-agnostic. It knows nothing about Lambda, API Gateway,
or HTTP — it takes a plain Python dict and returns a plain dict. That keeps it
trivially reusable by both the Lambda handler and the local FastAPI server, and
trivially unit-testable.

Beyond raw prediction it attaches two quality signals to every response:

* **confidence** — predictions below ``CONFIDENCE_THRESHOLD`` are marked
  ``low_confidence`` so callers can route them to a human or a fallback instead
  of treating a 40%-confident guess as fact.
* **drift** — inputs far outside the training distribution are flagged (see
  :mod:`src.drift`). A confident prediction on an out-of-distribution input is
  the classic silent failure of a deployed model.

Neither signal rejects the request; both are advisory and surfaced in the
response and as metrics, so operators can alarm on rates rather than having
traffic dropped by a heuristic.
"""

from __future__ import annotations

from typing import Any

from . import config, drift
from .config import TARGET_NAMES
from .registry import get_model
from .validation import (  # noqa: F401 - ValidationError re-exported for callers
    InferenceError,
    ModelUnavailableError,
    PayloadTooLargeError,
    ValidationError,
    validate_payload,
)

__all__ = [
    "InferenceError",
    "ModelUnavailableError",
    "PayloadTooLargeError",
    "ValidationError",
    "get_model",
    "parse_instances",
    "predict",
]


def parse_instances(payload: dict[str, Any]) -> list[list[float]]:
    """Validate a payload and return just the feature matrix.

    Retained as the simple entry point for callers that only need the vectors.
    """
    vectors, _ = validate_payload(payload)
    return vectors


def predict(payload: dict[str, Any], model: Any = None) -> dict[str, Any]:
    """Validate, score, and annotate a batch of instances."""
    model = model if model is not None else get_model()
    vectors, report = validate_payload(payload)

    class_indices = model.predict(vectors)
    probabilities = model.predict_proba(vectors)

    metadata = getattr(model, "metadata_", {})
    reference = metadata.get("reference_stats")
    threshold = config.confidence_threshold()

    predictions: list[dict[str, Any]] = []
    drift_reports: list[dict[str, Any]] = []
    low_confidence_count = 0

    for vector, idx, probs in zip(vectors, class_indices, probabilities, strict=True):
        confidence = float(max(probs))
        is_low = confidence < threshold
        low_confidence_count += int(is_low)

        drift_report = drift.score_instance(vector, reference)
        drift_reports.append(drift_report)

        predictions.append(
            {
                "class_id": int(idx),
                "class_name": TARGET_NAMES[int(idx)],
                "confidence": round(confidence, 4),
                "low_confidence": is_low,
                "probabilities": {
                    TARGET_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)
                },
                "drift": drift_report,
            }
        )

    response: dict[str, Any] = {
        "predictions": predictions,
        "model_version": metadata.get("model_version", "unknown"),
        "summary": {
            "batch_size": report["batch_size"],
            "low_confidence_count": low_confidence_count,
            "confidence_threshold": threshold,
            **drift.summarise(drift_reports),
        },
    }

    # Surface schema drift so a client sending fields we ignore can notice.
    if report["unknown_fields"]:
        response["warnings"] = [
            f"Ignored unknown field(s): {report['unknown_fields']}."
        ]

    return response
