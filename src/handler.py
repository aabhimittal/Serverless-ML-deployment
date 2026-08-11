"""AWS Lambda entry point (API Gateway / Lambda Function URL proxy integration).

Responsibilities kept here (and *only* here): translate between the HTTP/event
world and the transport-agnostic :mod:`src.inference` layer, and turn errors into
sensible HTTP status codes. All the ML logic lives in ``inference``.

On top of plain request/response translation this handler implements the
operational behaviour a production Lambda needs:

* **Warmup pings** are recognised and answered without touching the model, so
  keep-alive schedulers cost microseconds instead of a full inference.
* **A time-budget guard** refuses work when too little execution time remains,
  turning a guaranteed timeout (which returns no useful body and bills for the
  full duration) into an immediate, retryable 503.
* **Correlation IDs** flow from the caller's header (or the Lambda request ID)
  into every log line and back out in the response headers.
* **Structured logs and EMF metrics** are emitted for every invocation,
  including cold-start attribution and a model-latency breakdown.
* **Errors carry machine-readable codes** and map onto distinct status codes
  (400 / 413 / 503 / 500) so callers can tell "your input was wrong" from
  "retry in a moment".
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from . import config, observability
from .inference import predict
from .observability import correlation_id, emit_metrics, log, timed
from .registry import get_model, model_metadata
from .validation import (
    InferenceError,
    TimeBudgetExceededError,
    ValidationError,
    check_payload_size,
)

# Event shapes used by keep-alive schedulers to hold containers warm.
_WARMUP_SOURCES = {"serverless-plugin-warmup", "aws.events"}


def _response(
    status_code: int,
    body: dict[str, Any],
    request_id: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build an API Gateway proxy-integration response."""
    headers = {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": "*",
        "Cache-Control": "no-store",
    }
    if request_id:
        headers["X-Request-Id"] = request_id
    if extra_headers:
        headers.update(extra_headers)
    return {
        "statusCode": status_code,
        "headers": headers,
        "body": json.dumps(body, default=str),
    }


def _is_warmup(event: dict[str, Any]) -> bool:
    """Detect a keep-alive ping rather than a real inference request."""
    if not isinstance(event, dict):
        return False
    if event.get("warmer") is True or event.get("source") in _WARMUP_SOURCES:
        return True
    return event.get("detail-type") == "Scheduled Event"


def _remaining_millis(context: Any) -> float | None:
    """Milliseconds of execution time left, if the runtime exposes it."""
    getter = getattr(context, "get_remaining_time_in_millis", None)
    if not callable(getter):
        return None
    try:
        return float(getter())
    except Exception:  # noqa: BLE001 - never fail a request over instrumentation
        return None


def _check_time_budget(context: Any) -> None:
    """Refuse to start work that cannot finish inside the remaining time."""
    remaining = _remaining_millis(context)
    if remaining is not None and remaining < config.min_remaining_millis():
        raise TimeBudgetExceededError(
            f"Only {remaining:.0f}ms of execution time remains, below the "
            f"{config.min_remaining_millis()}ms required to serve a request safely."
        )


def _parse_body(event: dict[str, Any]) -> Any:
    """Extract and size-check the JSON body from an API Gateway event.

    API Gateway delivers the request body as a (possibly base64-encoded) string
    in ``event["body"]``. Direct/test invocations may instead pass a dict.
    """
    body = event.get("body", event) if isinstance(event, dict) else event

    if isinstance(body, (dict, list)):
        return body  # direct invocation or already-parsed

    if body is None or body == "":
        raise ValidationError("Request body is empty.")

    if isinstance(event, dict) and event.get("isBase64Encoded"):
        try:
            body = base64.b64decode(body, validate=True).decode("utf-8")
        except (binascii.Error, ValueError, UnicodeDecodeError) as exc:
            raise ValidationError(f"Body is not valid base64-encoded UTF-8: {exc}.") from exc

    # Size-check the raw text before parsing: parsing is where the memory goes.
    check_payload_size(body)

    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Body is not valid JSON: {exc.msg} (at position {exc.pos}).") from exc
    except RecursionError as exc:
        # Deeply nested JSON is a denial-of-service vector against the parser.
        raise ValidationError("Body is nested too deeply to parse.") from exc


def predict_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda handler for POST /predict."""
    request_id = correlation_id(event if isinstance(event, dict) else None, context)
    cold_start = observability.is_cold_start()
    timings: dict[str, float] = {}

    if _is_warmup(event):
        observability.mark_warm()
        log("info", "Warmup ping", request_id=request_id, cold_start=cold_start)
        return _response(200, {"status": "warm", "cold_start": cold_start}, request_id)

    try:
        _check_time_budget(context)

        with timed(timings, "parse_ms"):
            payload = _parse_body(event)

        with timed(timings, "model_ms"):
            result = predict(payload)

        summary = result.get("summary", {})
        emit_metrics(
            {
                "Invocations": 1,
                "ColdStarts": 1 if cold_start else 0,
                "BatchSize": summary.get("batch_size", 0),
                "LowConfidencePredictions": summary.get("low_confidence_count", 0),
                "DriftFlaggedInstances": summary.get("instances_flagged", 0),
                "ModelLatency": timings.get("model_ms", 0.0),
            },
            units={"ModelLatency": "Milliseconds"},
            dimensions={"operation": "predict"},
            request_id=request_id,
        )
        log(
            "info",
            "Prediction served",
            request_id=request_id,
            cold_start=cold_start,
            status_code=200,
            **timings,
            **summary,
        )

        result["request_id"] = request_id
        return _response(200, result, request_id)

    except InferenceError as exc:
        return _error_response(exc, request_id, cold_start)
    except FileNotFoundError as exc:
        # Model artifact missing: retryable from the caller's perspective.
        log("error", "Model artifact missing", request_id=request_id, error=str(exc))
        emit_metrics({"Errors": 1}, dimensions={"operation": "predict", "error": "model_unavailable"})
        return _response(
            503,
            {"error": "model_unavailable", "message": str(exc), "request_id": request_id},
            request_id,
            {"Retry-After": "5"},
        )
    except Exception as exc:  # noqa: BLE001 - last line of defence, never 500 silently
        log(
            "error",
            "Unhandled error during prediction",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        emit_metrics({"Errors": 1}, dimensions={"operation": "predict", "error": "internal_error"})
        # Do not leak internal exception text to the caller; it is in the logs,
        # keyed by request_id, which is what an operator actually needs.
        return _response(
            500,
            {
                "error": "internal_error",
                "message": "An internal error occurred. Quote the request_id when reporting it.",
                "request_id": request_id,
            },
            request_id,
        )
    finally:
        observability.mark_warm()


def _error_response(exc: InferenceError, request_id: str, cold_start: bool) -> dict[str, Any]:
    """Map a typed inference error onto its HTTP response."""
    status = getattr(exc, "status_code", 400)
    code = getattr(exc, "error_code", "bad_request")
    log(
        "warning" if status < 500 else "error",
        "Request rejected",
        request_id=request_id,
        cold_start=cold_start,
        status_code=status,
        error_code=code,
        error=str(exc),
    )
    emit_metrics({"Errors": 1}, dimensions={"operation": "predict", "error": code})
    headers = {"Retry-After": "1"} if status == 503 else None
    return _response(
        status,
        {"error": code, "message": str(exc), "request_id": request_id},
        request_id,
        headers,
    )


def health_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda handler for GET /health — confirms the model loads and serves.

    Deliberately runs a real prediction rather than only checking that the file
    deserialises: a model that loads but cannot score is still broken, and a
    health check that misses that is worse than no health check.
    """
    request_id = correlation_id(event if isinstance(event, dict) else None, context)
    cold_start = observability.is_cold_start()

    if _is_warmup(event):
        observability.mark_warm()
        return _response(200, {"status": "warm", "cold_start": cold_start}, request_id)

    timings: dict[str, float] = {}
    try:
        with timed(timings, "load_ms"):
            model = get_model()

        # Smoke-score a canonical input so a broken estimator fails the probe.
        with timed(timings, "probe_ms"):
            model.predict([[5.1, 3.5, 1.4, 0.2]])

        metadata = model_metadata()
        body = {
            "status": "ok",
            "model_version": metadata.get("model_version", "unknown"),
            "test_accuracy": metadata.get("test_accuracy"),
            "trained_with_sklearn": metadata.get("trained_with_sklearn"),
            "cold_start": cold_start,
            "request_id": request_id,
            **timings,
        }
        log("info", "Health check passed", request_id=request_id, **timings)
        return _response(200, body, request_id)

    except Exception as exc:  # noqa: BLE001 - health must report, never raise
        log(
            "error",
            "Health check failed",
            request_id=request_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        emit_metrics({"HealthCheckFailures": 1}, dimensions={"operation": "health"})
        return _response(
            503,
            {"status": "unhealthy", "message": str(exc), "request_id": request_id},
            request_id,
            {"Retry-After": "5"},
        )
    finally:
        observability.mark_warm()


def _event_route(event: dict[str, Any]) -> tuple[str, str]:
    """Extract (method, path) across REST API v1, HTTP API v2, and Function URL events."""
    method = event.get("httpMethod")
    path = event.get("path")
    if method is None:  # HTTP API v2 / Lambda Function URL shape
        ctx = event.get("requestContext", {})
        http = ctx.get("http", {}) if isinstance(ctx, dict) else {}
        method = http.get("method", "POST")
        path = http.get("path", path or "/predict")
    return str(method).upper(), str(path or "/predict")


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Single container entry point that routes to the health or predict handler.

    Use this as the image ``CMD`` (``src.handler.lambda_handler``) when a single
    Lambda backs multiple routes. When each route has its own Lambda (the
    Serverless Framework / SAM setups in this repo), point each function at
    ``predict_handler`` / ``health_handler`` directly instead.
    """
    if _is_warmup(event):
        return predict_handler(event, context)

    method, path = _event_route(event)
    if method == "GET" and path.rstrip("/").endswith("health"):
        return health_handler(event, context)
    return predict_handler(event, context)
