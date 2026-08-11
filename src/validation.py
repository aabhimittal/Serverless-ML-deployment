"""Hardened request validation.

Everything here exists because of a failure mode seen in real deployments:

* ``NaN`` / ``Infinity`` — Python's ``json.loads`` accepts these **non-standard**
  literals by default. scikit-learn then raises deep inside ``predict``, which
  surfaces as an opaque 500. We reject them at the edge with a clear 400.
* ``True`` as a number — ``bool`` is a subclass of ``int`` in Python, so
  ``float(True)`` silently returns ``1.0``. A boolean in a float field is a
  client bug; coercing it hides the bug and poisons the prediction.
* Unbounded batches — one request asking for 10 million instances is a
  memory-exhaustion vector that takes down every other request sharing the
  container.
* Stringified numbers (``"5.1"``) — usually a serialisation bug upstream.
  Configurable, but rejected by default.
* Unknown fields — silent schema drift. Counted always, fatal in strict mode.

The rule throughout: fail fast, fail loudly, and say exactly which field was
wrong so the caller can fix it without reading our source.
"""

from __future__ import annotations

import math
from typing import Any

from . import config
from .config import FEATURE_NAMES


class InferenceError(Exception):
    """Base class for errors that map onto a specific HTTP status code."""

    status_code = 500
    error_code = "internal_error"


class ValidationError(InferenceError, ValueError):
    """Raised when an incoming payload does not match the expected schema.

    Subclasses ``ValueError`` so callers written against the plain-Python API
    can catch it without importing our exception hierarchy.
    """

    status_code = 400
    error_code = "bad_request"


class PayloadTooLargeError(ValidationError):
    """Raised when the request exceeds a configured size/count limit."""

    status_code = 413
    error_code = "payload_too_large"


class ModelUnavailableError(InferenceError):
    """Raised when the model artifact cannot be loaded."""

    status_code = 503
    error_code = "model_unavailable"


class TimeBudgetExceededError(InferenceError):
    """Raised when too little Lambda execution time remains to serve a request."""

    status_code = 503
    error_code = "insufficient_time_remaining"


def check_payload_size(raw: str | bytes | None) -> int:
    """Reject oversized bodies before spending CPU parsing them.

    Returns the measured size in bytes so the caller can record it as a metric.
    """
    if raw is None:
        return 0
    size = len(raw.encode("utf-8", errors="ignore")) if isinstance(raw, str) else len(raw)
    limit = config.max_payload_bytes()
    if size > limit:
        raise PayloadTooLargeError(
            f"Request body is {size} bytes, which exceeds the {limit} byte limit."
        )
    return size


def _coerce_number(name: str, value: Any) -> float:
    """Validate and convert a single feature value to a float.

    Rejects bools, ``None``, non-finite values, containers, and (by default)
    numeric strings.
    """
    # bool must be checked before int/float: bool is a subclass of int.
    if isinstance(value, bool):
        raise ValidationError(
            f"Feature '{name}' must be a number, got a boolean ({value!r}). "
            "Booleans are rejected because they silently coerce to 1.0/0.0."
        )

    if value is None:
        raise ValidationError(
            f"Feature '{name}' must be a number, got null. "
            "Impute missing values upstream rather than sending null."
        )

    if isinstance(value, (list, tuple, dict, set)):
        raise ValidationError(
            f"Feature '{name}' must be a scalar number, got {type(value).__name__}."
        )

    if isinstance(value, str):
        if not config.allow_numeric_strings():
            raise ValidationError(
                f"Feature '{name}' must be a number, got a string ({value!r}). "
                "Set ALLOW_NUMERIC_STRINGS=true to accept stringified numbers."
            )
        try:
            value = float(value.strip())
        except (TypeError, ValueError) as exc:
            raise ValidationError(
                f"Feature '{name}' must be a number, got {value!r}."
            ) from exc

    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValidationError(f"Feature '{name}' must be a number, got {value!r}.") from exc

    # NaN and +/-Infinity survive json.loads in Python but break the estimator.
    if math.isnan(number):
        raise ValidationError(
            f"Feature '{name}' is NaN. NaN is not a valid model input; "
            "handle missing data before calling the API."
        )
    if math.isinf(number):
        raise ValidationError(f"Feature '{name}' is infinite ({value!r}), which is not a valid input.")

    return number


def validate_instance(record: Any, index: int = 0) -> list[float]:
    """Validate one record and return its feature vector in canonical order."""
    if not isinstance(record, dict):
        raise ValidationError(
            f"Instance at index {index} must be an object with keys "
            f"{list(FEATURE_NAMES)}, got {type(record).__name__}."
        )

    missing = [name for name in FEATURE_NAMES if name not in record]
    if missing:
        raise ValidationError(
            f"Instance at index {index} is missing required feature(s): {missing}."
        )

    unknown = [key for key in record if key not in FEATURE_NAMES]
    if unknown and config.strict_schema():
        raise ValidationError(
            f"Instance at index {index} has unknown field(s): {sorted(map(str, unknown))}. "
            "Set STRICT_SCHEMA=false to ignore unexpected fields."
        )

    vector: list[float] = []
    for name in FEATURE_NAMES:
        try:
            vector.append(_coerce_number(name, record[name]))
        except ValidationError as exc:
            # Re-raise with the batch position attached. Without this, a bad
            # value in a 500-instance batch gives the caller no way to find the
            # offending record.
            raise ValidationError(f"Instance at index {index}: {exc}") from exc
    return vector


def validate_payload(payload: Any) -> tuple[list[list[float]], dict[str, Any]]:
    """Validate a full request payload.

    Accepts either ``{"instances": [...]}`` (batch) or a bare record (single).
    Returns the feature matrix plus a report describing anything noteworthy
    (unknown fields seen, batch size) for logging and metrics.
    """
    if not isinstance(payload, dict):
        raise ValidationError(
            f"Request body must be a JSON object, got {type(payload).__name__}."
        )

    if "instances" in payload:
        instances = payload["instances"]
        if not isinstance(instances, list):
            raise ValidationError(
                f"'instances' must be an array, got {type(instances).__name__}."
            )
        if not instances:
            raise ValidationError("'instances' must be a non-empty array.")
    else:
        instances = [payload]

    limit = config.max_batch_size()
    if len(instances) > limit:
        raise PayloadTooLargeError(
            f"Batch contains {len(instances)} instances, which exceeds the "
            f"limit of {limit}. Split the request into smaller batches."
        )

    unknown_fields: set[str] = set()
    for record in instances:
        if isinstance(record, dict):
            unknown_fields.update(
                str(key) for key in record if key not in FEATURE_NAMES and key != "instances"
            )

    vectors = [validate_instance(record, idx) for idx, record in enumerate(instances)]

    report = {
        "batch_size": len(vectors),
        "unknown_fields": sorted(unknown_fields),
    }
    return vectors, report
