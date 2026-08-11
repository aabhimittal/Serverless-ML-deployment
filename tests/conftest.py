"""Shared pytest fixtures.

Trains a real (tiny, fast) model once per test session and points the whole
inference stack at it via the ``MODEL_PATH`` env var, so tests never depend on a
pre-committed artifact.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Operational env vars that individual tests set. Cleared between tests so a
# test that tweaks a limit cannot leak that setting into unrelated tests.
_TUNABLE_ENV_VARS = (
    "MAX_BATCH_SIZE",
    "MAX_PAYLOAD_BYTES",
    "STRICT_SCHEMA",
    "ALLOW_NUMERIC_STRINGS",
    "CONFIDENCE_THRESHOLD",
    "DRIFT_Z_THRESHOLD",
    "MIN_REMAINING_MILLIS",
    "MODEL_S3_URI",
    "MODEL_SHA256",
    "MODEL_CACHE_DIR",
    "METRICS_ENABLED",
    "LOG_LEVEL",
)


@pytest.fixture(scope="session", autouse=True)
def trained_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train and persist a model, wiring every module to load it."""
    model_path = tmp_path_factory.mktemp("model") / "model.joblib"
    os.environ["MODEL_PATH"] = str(model_path)
    # Keep EMF metric lines out of test output; individual tests re-enable it.
    os.environ["METRICS_ENABLED"] = "false"

    # Import lazily so the env var above is set before src.config is read.
    from src import config, model, registry

    config.MODEL_PATH = model_path
    result = model.train()
    model.save(result.pipeline, model_path)

    registry.reset()
    return model_path


@pytest.fixture(autouse=True)
def _clean_environment(trained_model: Path):
    """Reset caches and tunable env vars around every test."""
    from src import config, registry

    for name in _TUNABLE_ENV_VARS:
        os.environ.pop(name, None)
    os.environ["METRICS_ENABLED"] = "false"

    config.MODEL_PATH = trained_model
    registry.reset()
    yield
    for name in _TUNABLE_ENV_VARS:
        os.environ.pop(name, None)
    os.environ["METRICS_ENABLED"] = "false"
    config.MODEL_PATH = trained_model
    registry.reset()


@pytest.fixture
def setosa() -> dict[str, float]:
    """A textbook setosa measurement, well inside the training distribution."""
    return {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2,
    }


class FakeLambdaContext:
    """Minimal stand-in for the AWS Lambda context object."""

    def __init__(self, remaining_ms: float = 30_000, aws_request_id: str = "test-request-id"):
        self._remaining = remaining_ms
        self.aws_request_id = aws_request_id
        self.function_name = "test-function"

    def get_remaining_time_in_millis(self) -> float:
        return self._remaining


@pytest.fixture
def lambda_context() -> FakeLambdaContext:
    return FakeLambdaContext()
