"""AWS Lambda entry point (API Gateway / Lambda Function URL proxy integration).

Responsibilities kept here (and *only* here): translate between the HTTP/event
world and the transport-agnostic :mod:`src.inference` layer, and turn errors into
sensible HTTP status codes. All the ML logic lives in ``inference``.
"""

from __future__ import annotations

import json
from typing import Any

from .inference import ValidationError, get_model, predict


def _response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    """Build an API Gateway proxy-integration response."""
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
        },
        "body": json.dumps(body),
    }


def _parse_body(event: dict[str, Any]) -> dict[str, Any]:
    """Extract the JSON body from an API Gateway event.

    API Gateway delivers the request body as a (possibly base64-encoded) string
    in ``event["body"]``. Direct/test invocations may instead pass a dict.
    """
    body = event.get("body", event)
    if isinstance(body, (dict, list)):
        return body  # direct invocation or already-parsed
    if body is None or body == "":
        raise ValidationError("Request body is empty.")
    if event.get("isBase64Encoded"):
        import base64

        body = base64.b64decode(body).decode("utf-8")
    try:
        return json.loads(body)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Body is not valid JSON: {exc.msg}.") from exc


def predict_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda handler for POST /predict."""
    try:
        payload = _parse_body(event)
        result = predict(payload)
        return _response(200, result)
    except ValidationError as exc:
        return _response(400, {"error": "bad_request", "message": str(exc)})
    except FileNotFoundError as exc:
        return _response(503, {"error": "model_unavailable", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001 - last line of defence, never 500 silently
        return _response(
            500, {"error": "internal_error", "message": f"{type(exc).__name__}: {exc}"}
        )


def health_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda handler for GET /health — confirms the model loads and serves."""
    try:
        model = get_model()
        metadata = getattr(model, "metadata_", {})
        return _response(
            200,
            {
                "status": "ok",
                "model_version": metadata.get("model_version", "unknown"),
                "test_accuracy": metadata.get("test_accuracy"),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return _response(503, {"status": "unhealthy", "message": str(exc)})


def _event_route(event: dict[str, Any]) -> tuple[str, str]:
    """Extract (method, path) across REST API v1, HTTP API v2, and Function URL events."""
    method = event.get("httpMethod")
    path = event.get("path")
    if method is None:  # HTTP API v2 / Lambda Function URL shape
        ctx = event.get("requestContext", {}).get("http", {})
        method = ctx.get("method", "POST")
        path = ctx.get("path", path or "/predict")
    return method.upper(), path or "/predict"


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Single container entry point that routes to the health or predict handler.

    Use this as the image ``CMD`` (``src.handler.lambda_handler``) when a single
    Lambda backs multiple routes. When each route has its own Lambda (the
    Serverless Framework / SAM setups in this repo), point each function at
    ``predict_handler`` / ``health_handler`` directly instead.
    """
    method, path = _event_route(event)
    if method == "GET" and path.rstrip("/").endswith("health"):
        return health_handler(event, context)
    return predict_handler(event, context)
