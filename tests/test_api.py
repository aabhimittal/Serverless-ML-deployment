"""Tests for the local FastAPI server.

Skipped automatically if FastAPI / httpx aren't installed, so the core test
suite still runs in a minimal environment.
"""

from __future__ import annotations

import json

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
    # The local server applies the same validation rules as Lambda, so a missing
    # field returns 400 here exactly as it would in production (not Pydantic's 422).
    response = client.post("/predict", json={"instances": [{"sepal_length": 5.1}]})
    assert response.status_code == 400


def test_local_api_matches_lambda_status_codes():
    """The whole point of sharing the inference layer: identical behaviour."""
    from src.handler import predict_handler

    bad_payload = {"instances": [{"sepal_length": 5.1}]}
    local = client.post("/predict", json=bad_payload)
    lambda_response = predict_handler({"body": json.dumps(bad_payload)}, None)
    assert local.status_code == lambda_response["statusCode"] == 400


def test_api_rejects_nan_like_lambda():
    response = client.post(
        "/predict",
        content='{"instances": [{"sepal_length": NaN, "sepal_width": 3.5, '
        '"petal_length": 1.4, "petal_width": 0.2}]}',
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
