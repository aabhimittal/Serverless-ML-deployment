"""Shared pytest fixtures.

Trains a real (tiny, fast) model once per test session and points the whole
inference stack at it via the ``MODEL_PATH`` env var, so tests never depend on a
pre-committed artifact.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def trained_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train and persist a model, wiring every module to load it."""
    model_path = tmp_path_factory.mktemp("model") / "model.joblib"
    os.environ["MODEL_PATH"] = str(model_path)

    # Import lazily so the env var above is set before src.config is read.
    from src import config, inference, model

    config.MODEL_PATH = model_path
    result = model.train()
    model.save(result.pipeline, model_path)

    # Clear any cached model from a previous run within the same process.
    inference.get_model.cache_clear()
    return model_path


@pytest.fixture(autouse=True)
def _clear_model_cache():
    """Ensure each test starts from the freshly trained artifact."""
    from src import inference

    inference.get_model.cache_clear()
    yield
    inference.get_model.cache_clear()
