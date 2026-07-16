"""Tests for the AWS Lambda handler (API Gateway proxy integration shape)."""

from __future__ import annotations

import json

from src.handler import health_handler, predict_handler

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def _api_gateway_event(body: dict) -> dict:
    return {"httpMethod": "POST", "path": "/predict", "body": json.dumps(body)}


def test_predict_handler_success():
    event = _api_gateway_event({"instances": [SETOSA]})
    response = predict_handler(event, None)

    assert response["statusCode"] == 200
    assert response["headers"]["Content-Type"] == "application/json"
    body = json.loads(response["body"])
    assert body["predictions"][0]["class_name"] == "setosa"


def test_predict_handler_accepts_direct_dict_body():
    # Direct (non-HTTP) invocation: body is already a dict.
    response = predict_handler({"body": SETOSA}, None)
    assert response["statusCode"] == 200


def test_predict_handler_bad_json_returns_400():
    response = predict_handler({"body": "{not json"}, None)
    assert response["statusCode"] == 400
    assert json.loads(response["body"])["error"] == "bad_request"


def test_predict_handler_missing_feature_returns_400():
    incomplete = {k: v for k, v in SETOSA.items() if k != "petal_width"}
    response = predict_handler(_api_gateway_event(incomplete), None)
    assert response["statusCode"] == 400


def test_predict_handler_empty_body_returns_400():
    response = predict_handler({"body": ""}, None)
    assert response["statusCode"] == 400


def test_health_handler_ok():
    response = health_handler({}, None)
    assert response["statusCode"] == 200
    assert json.loads(response["body"])["status"] == "ok"
