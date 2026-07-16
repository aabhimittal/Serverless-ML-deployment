"""Tests for the local FastAPI server.

Skipped automatically if FastAPI / httpx aren't installed, so the core test
suite still runs in a minimal environment.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # required by starlette's TestClient

from fastapi.testclient import TestClient  # noqa: E402

from src.api import app  # noqa: E402

client = TestClient(app)

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_endpoint():
    response = client.post("/predict", json={"instances": [SETOSA]})
    assert response.status_code == 200
    assert response.json()["predictions"][0]["class_name"] == "setosa"


def test_predict_endpoint_validation_error():
    # Missing a required field -> FastAPI/pydantic returns 422.
    response = client.post("/predict", json={"instances": [{"sepal_length": 5.1}]})
    assert response.status_code == 422
