"""Shared configuration and constants.

Centralising these values keeps the training script, the inference layer, the
Lambda handler, and the tests in agreement about where the model lives and what
its inputs/outputs look like.

Every operational knob is readable from an environment variable, because
environment variables are the only configuration surface a Lambda function has
at deploy time. Values are resolved through helpers rather than captured at
import time so tests (and warm containers that get reconfigured) can override
them without reimporting the package.
"""

from __future__ import annotations

import os
from pathlib import Path

# Repository root (two levels up from this file: src/config.py -> repo root).
ROOT_DIR = Path(__file__).resolve().parent.parent

# Where the serialised model artifact is written and read from.
# Overridable via the MODEL_PATH env var so the Lambda runtime (which unpacks
# the artifact next to the code) and CI can point at a different location.
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT_DIR / "model" / "model.joblib"))

# The Iris feature schema. Order matters: incoming feature vectors are assembled
# in exactly this order before being passed to the model.
FEATURE_NAMES: tuple[str, ...] = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)

# Human-readable class labels, indexed by the model's integer output.
TARGET_NAMES: tuple[str, ...] = ("setosa", "versicolor", "virginica")


# --------------------------------------------------------------------------- #
# Environment helpers
# --------------------------------------------------------------------------- #
def _env_int(name: str, default: int) -> int:
    """Read a positive int from the environment, falling back on bad input.

    A malformed env var must never take the service down at cold start, so an
    unparseable value degrades to the default rather than raising.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    # Reject NaN/inf configuration outright.
    return value if value == value and value not in (float("inf"), float("-inf")) else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --------------------------------------------------------------------------- #
# Request limits (defence against oversized / abusive payloads)
# --------------------------------------------------------------------------- #
def max_batch_size() -> int:
    """Maximum number of instances accepted in a single request.

    Unbounded batches are a memory-exhaustion vector: one request can OOM the
    container and take out every other request sharing it.
    """
    return _env_int("MAX_BATCH_SIZE", 500)


def max_payload_bytes() -> int:
    """Maximum accepted request-body size in bytes (default 1 MiB).

    API Gateway caps payloads at 10 MB, which is far more than this model needs.
    Rejecting early avoids paying to parse megabytes of JSON.
    """
    return _env_int("MAX_PAYLOAD_BYTES", 1024 * 1024)


def strict_schema() -> bool:
    """When true, unknown fields in an instance are rejected rather than ignored.

    Defaults to false (ignore + count a metric) so a client adding a field does
    not cause an outage. Turn on in environments where schema drift should fail
    loudly.
    """
    return _env_bool("STRICT_SCHEMA", False)


def allow_numeric_strings() -> bool:
    """When true, accept ``"5.1"`` as well as ``5.1`` for a feature value.

    Off by default: a stringified number usually means a client serialisation
    bug, and silently coercing hides it.
    """
    return _env_bool("ALLOW_NUMERIC_STRINGS", False)


# --------------------------------------------------------------------------- #
# Prediction quality thresholds
# --------------------------------------------------------------------------- #
def confidence_threshold() -> float:
    """Predictions below this confidence are flagged as low confidence.

    Set to 0 to disable flagging.
    """
    return _env_float("CONFIDENCE_THRESHOLD", 0.70)


def drift_z_threshold() -> float:
    """|z-score| beyond which a feature value is considered out-of-distribution.

    6 sigma is deliberately permissive: this is meant to catch unit errors and
    upstream pipeline breakage, not ordinary tail values.
    """
    return _env_float("DRIFT_Z_THRESHOLD", 6.0)


# --------------------------------------------------------------------------- #
# Runtime / operational
# --------------------------------------------------------------------------- #
def min_remaining_millis() -> int:
    """Refuse to start work when less than this much Lambda time remains.

    Starting inference with 50 ms left burns the caller's latency budget and
    then times out anyway; failing fast returns a retryable error instead.
    """
    return _env_int("MIN_REMAINING_MILLIS", 250)


def service_name() -> str:
    return os.environ.get("SERVICE_NAME", "serverless-ml-deployment")


def stage() -> str:
    return os.environ.get("STAGE", os.environ.get("ENVIRONMENT", "dev"))


def metrics_namespace() -> str:
    return os.environ.get("METRICS_NAMESPACE", "ServerlessML")


def metrics_enabled() -> bool:
    """Emit CloudWatch EMF metric lines. Disabled in tests to keep output clean."""
    return _env_bool("METRICS_ENABLED", True)


def log_level() -> str:
    return os.environ.get("LOG_LEVEL", "INFO").upper()


def model_s3_uri() -> str | None:
    """Optional ``s3://bucket/key`` to fetch the model from at cold start."""
    uri = os.environ.get("MODEL_S3_URI", "").strip()
    return uri or None


def model_sha256() -> str | None:
    """Optional expected SHA-256 of the model artifact, verified before loading."""
    digest = os.environ.get("MODEL_SHA256", "").strip().lower()
    return digest or None
