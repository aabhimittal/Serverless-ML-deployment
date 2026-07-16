"""Inference layer: model caching, payload validation, and prediction.

This module is transport-agnostic. It knows nothing about Lambda, API Gateway,
or HTTP — it takes a plain Python dict (or list of dicts) and returns a plain
dict. That keeps it trivially reusable by both the Lambda handler and the local
FastAPI server, and trivially unit-testable.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from sklearn.pipeline import Pipeline

from .config import FEATURE_NAMES, TARGET_NAMES
from .model import load


class ValidationError(ValueError):
    """Raised when an incoming payload does not match the expected schema."""


@lru_cache(maxsize=1)
def get_model() -> Pipeline:
    """Return the model, loading it once per process.

    On AWS Lambda the module stays resident between invocations on a warm
    container, so ``lru_cache`` means we pay the deserialisation cost only on a
    cold start rather than on every request.
    """
    return load()


def _coerce_features(record: dict[str, Any]) -> list[float]:
    """Validate a single record and return its feature vector in canonical order."""
    if not isinstance(record, dict):
        raise ValidationError(
            f"Each instance must be an object with keys {list(FEATURE_NAMES)}, "
            f"got {type(record).__name__}."
        )

    missing = [name for name in FEATURE_NAMES if name not in record]
    if missing:
        raise ValidationError(f"Missing required feature(s): {missing}.")

    vector: list[float] = []
    for name in FEATURE_NAMES:
        value = record[name]
        try:
            vector.append(float(value))
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"Feature '{name}' must be a number, got {value!r}."
            ) from exc
    return vector


def parse_instances(payload: dict[str, Any]) -> list[list[float]]:
    """Extract and validate a batch of feature vectors from a request payload.

    Accepts either:
        {"instances": [{...}, {...}]}   (batch)
        {"sepal_length": ..., ...}      (single record shorthand)
    """
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    if "instances" in payload:
        instances = payload["instances"]
        if not isinstance(instances, list) or not instances:
            raise ValidationError("'instances' must be a non-empty array.")
    else:
        # Treat the whole body as a single record.
        instances = [payload]

    return [_coerce_features(record) for record in instances]


def predict(payload: dict[str, Any], model: Pipeline | None = None) -> dict[str, Any]:
    """Run prediction on a validated payload and build the response body."""
    model = model or get_model()
    vectors = parse_instances(payload)

    class_indices = model.predict(vectors)
    probabilities = model.predict_proba(vectors)

    predictions = []
    for idx, probs in zip(class_indices, probabilities, strict=True):
        predictions.append(
            {
                "class_id": int(idx),
                "class_name": TARGET_NAMES[int(idx)],
                "confidence": round(float(max(probs)), 4),
                "probabilities": {
                    TARGET_NAMES[i]: round(float(p), 4) for i, p in enumerate(probs)
                },
            }
        )

    metadata = getattr(model, "metadata_", {})
    return {
        "predictions": predictions,
        "model_version": metadata.get("model_version", "unknown"),
    }
