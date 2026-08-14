"""Structured logging and metrics for a serverless runtime.

Two things make debugging a Lambda different from debugging a server:

1. You cannot attach a debugger or shell in. Logs are the only forensic record,
   so they must be structured (queryable in CloudWatch Logs Insights) and must
   carry a correlation ID that ties a log line to the exact request a caller
   complained about.
2. Calling a metrics API from inside the handler adds latency to every request
   and can itself fail. The AWS-native answer is **EMF** (Embedded Metric
   Format): print a specially-shaped JSON line to stdout and CloudWatch
   extracts metrics from it asynchronously, at zero request-path cost.

Both are implemented here with no third-party dependencies, so nothing extra
ships in the Lambda image.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import contextmanager
from typing import Any

from . import config

# Set at import time. A module-level import happens once per container, so this
# is True only for the invocation that paid the cold-start cost.
_COLD_START = True

_LOGGER_NAME = "serverless_ml"


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON for CloudWatch Logs Insights."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "message": record.getMessage(),
            "service": config.service_name(),
            "stage": config.stage(),
        }
        # Anything attached via logger.info(..., extra={"context": {...}}).
        context = getattr(record, "context", None)
        if isinstance(context, dict):
            payload.update(context)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        try:
            return json.dumps(payload, default=str)
        except (TypeError, ValueError):
            # Logging must never raise; fall back to a plain message.
            return json.dumps({"level": record.levelname, "message": record.getMessage()})


class _StdoutHandler(logging.StreamHandler):
    """Resolve ``sys.stdout`` at emit time instead of binding it at construction.

    A plain ``StreamHandler(sys.stdout)`` captures whatever object ``sys.stdout``
    happens to be when the logger is first built. The logger is built once per
    container and lives for its whole lifetime, so if anything later replaces
    ``sys.stdout`` the handler keeps writing to the old, now-dead stream and the
    logs silently vanish — the worst possible failure mode for a logger.
    """

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, value):  # noqa: D102 - StreamHandler.__init__ assigns here
        pass


def get_logger() -> logging.Logger:
    """Return the configured package logger.

    AWS Lambda installs its own root handler, so we attach our formatter to a
    dedicated logger and disable propagation to avoid duplicate lines.
    """
    logger = logging.getLogger(_LOGGER_NAME)
    if not logger.handlers:
        handler = _StdoutHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(getattr(logging, config.log_level(), logging.INFO))
    return logger


def log(level: str, message: str, **fields: Any) -> None:
    """Emit a structured log line with arbitrary extra fields."""
    logger = get_logger()
    log_fn = getattr(logger, level.lower(), logger.info)
    log_fn(message, extra={"context": fields})


def is_cold_start() -> bool:
    """True on the first invocation handled by this container."""
    return _COLD_START


def mark_warm() -> None:
    """Flip the cold-start flag once the first invocation has been served."""
    global _COLD_START
    _COLD_START = False


def reset_cold_start() -> None:
    """Test helper: pretend this is a fresh container."""
    global _COLD_START
    _COLD_START = True


def correlation_id(event: dict[str, Any] | None, context: Any = None) -> str:
    """Derive a correlation ID for this request.

    Preference order: a caller-supplied request-ID header (so a client can tie
    its own logs to ours), then the Lambda request ID, then a fresh UUID.
    Header lookup is case-insensitive because HTTP header casing is not
    guaranteed across API Gateway integrations.
    """
    if isinstance(event, dict):
        headers = event.get("headers")
        if isinstance(headers, dict):
            for key, value in headers.items():
                if isinstance(key, str) and key.lower() in {
                    "x-request-id",
                    "x-correlation-id",
                    "x-amzn-requestid",
                }:
                    if isinstance(value, str) and value.strip():
                        # Cap length so a hostile header cannot bloat every log line.
                        return value.strip()[:128]

    request_id = getattr(context, "aws_request_id", None)
    if isinstance(request_id, str) and request_id:
        return request_id

    return str(uuid.uuid4())


def emit_metrics(
    metrics: dict[str, float],
    units: dict[str, str] | None = None,
    dimensions: dict[str, str] | None = None,
    **properties: Any,
) -> None:
    """Emit a CloudWatch EMF line so metrics are extracted from the log stream.

    This is fire-and-forget by design: metrics must never fail a request, so
    every error here is swallowed.
    """
    if not config.metrics_enabled() or not metrics:
        return

    units = units or {}
    dims = {"service": config.service_name(), "stage": config.stage()}
    if dimensions:
        dims.update({k: str(v) for k, v in dimensions.items()})

    document: dict[str, Any] = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": config.metrics_namespace(),
                    "Dimensions": [list(dims.keys())],
                    "Metrics": [
                        {"Name": name, "Unit": units.get(name, "None")} for name in metrics
                    ],
                }
            ],
        },
    }
    document.update(dims)
    document.update(metrics)
    document.update(properties)

    try:
        print(json.dumps(document, default=str))
    except Exception:  # noqa: BLE001 - metrics must never break the request path
        pass


@contextmanager
def timed(store: dict[str, float], key: str):
    """Context manager that records elapsed milliseconds into ``store[key]``.

    Uses a monotonic clock so NTP adjustments cannot produce negative durations.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        store[key] = round((time.perf_counter() - start) * 1000, 3)


def runtime_context() -> dict[str, Any]:
    """Lambda runtime facts worth attaching to logs when diagnosing an incident."""
    return {
        "function_name": os.environ.get("AWS_LAMBDA_FUNCTION_NAME"),
        "function_version": os.environ.get("AWS_LAMBDA_FUNCTION_VERSION"),
        "memory_mb": os.environ.get("AWS_LAMBDA_FUNCTION_MEMORY_SIZE"),
        "region": os.environ.get("AWS_REGION"),
    }
