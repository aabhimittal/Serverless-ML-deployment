"""Malformed, hostile, and protocol-level payload edge cases.

These exercise the boundary between API Gateway and the handler: the shapes an
attacker or a buggy client can actually put on the wire.
"""

from __future__ import annotations

import base64
import json
import os

import pytest

from src.handler import health_handler, lambda_handler, predict_handler
from src.validation import ValidationError, validate_payload

BASE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def _body(payload) -> dict:
    return {"body": json.dumps(payload)}


# --------------------------------------------------------------------------- #
# Structurally wrong bodies
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw",
    [
        "",              # empty body
        "   ",           # whitespace only
        "{not json",     # truncated object
        "[1, 2, 3",      # truncated array
        "undefined",     # JS-ism
        "{'a': 1}",      # single quotes
        '{"a": 1,}',     # trailing comma
    ],
)
def test_malformed_json_returns_400(raw):
    response = predict_handler({"body": raw}, None)
    assert response["statusCode"] == 400
    assert json.loads(response["body"])["error"] == "bad_request"


@pytest.mark.parametrize("payload", [None, [], [1, 2, 3], "a string", 42, True])
def test_non_object_json_bodies_rejected(payload):
    """A JSON array/scalar at the top level is not a valid request."""
    response = predict_handler(_body(payload), None)
    assert response["statusCode"] == 400


def test_instances_wrong_type_rejected():
    with pytest.raises(ValidationError, match="must be an array"):
        validate_payload({"instances": {"not": "a list"}})


@pytest.mark.parametrize("bad", [None, 5, "text", [1, 2]])
def test_non_object_instance_entries_rejected(bad):
    response = predict_handler(_body({"instances": [bad]}), None)
    assert response["statusCode"] == 400


def test_empty_instances_array_rejected():
    response = predict_handler(_body({"instances": []}), None)
    assert response["statusCode"] == 400


def test_deeply_nested_json_does_not_crash_the_handler():
    """A JSON bomb must produce a clean 4xx, never an unhandled 500."""
    depth = 20_000
    raw = "[" * depth + "]" * depth
    response = predict_handler({"body": raw}, None)
    assert response["statusCode"] in (400, 413)


def test_response_is_always_json_serialisable():
    """Every code path must produce a body json.loads can read back."""
    for event in [{"body": ""}, {"body": "{bad"}, _body(BASE), _body({"instances": []})]:
        response = predict_handler(event, None)
        assert isinstance(json.loads(response["body"]), dict)


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def test_base64_encoded_body_is_decoded():
    encoded = base64.b64encode(json.dumps({"instances": [BASE]}).encode()).decode()
    response = predict_handler({"body": encoded, "isBase64Encoded": True}, None)
    assert response["statusCode"] == 200


def test_invalid_base64_returns_400_not_500():
    response = predict_handler({"body": "!!!not-base64!!!", "isBase64Encoded": True}, None)
    assert response["statusCode"] == 400


def test_base64_of_invalid_utf8_returns_400():
    encoded = base64.b64encode(b"\xff\xfe\xfd").decode()
    response = predict_handler({"body": encoded, "isBase64Encoded": True}, None)
    assert response["statusCode"] == 400


def test_unicode_field_values_and_keys_do_not_crash():
    payload = {**BASE, "注釈": "テスト", "emoji": "🌸"}
    response = predict_handler(_body(payload), None)
    # Unknown fields are ignored by default, so this still scores.
    assert response["statusCode"] == 200


def test_null_bytes_in_string_value_rejected():
    payload = {**BASE, "sepal_length": "5.1\x00"}
    response = predict_handler(_body(payload), None)
    assert response["statusCode"] == 400


# --------------------------------------------------------------------------- #
# Schema drift
# --------------------------------------------------------------------------- #
def test_unknown_fields_ignored_by_default_but_reported():
    response = predict_handler(_body({**BASE, "petal_hue": 7}), None)
    assert response["statusCode"] == 200
    body = json.loads(response["body"])
    assert "warnings" in body
    assert "petal_hue" in body["warnings"][0]


def test_unknown_fields_rejected_in_strict_mode():
    os.environ["STRICT_SCHEMA"] = "true"
    response = predict_handler(_body({**BASE, "petal_hue": 7}), None)
    assert response["statusCode"] == 400
    assert "petal_hue" in json.loads(response["body"])["message"]


def test_duplicate_json_keys_take_last_value():
    """JSON allows duplicate keys; Python keeps the last. Assert it is not an error."""
    raw = '{"sepal_length": 1.0, "sepal_length": 5.1, "sepal_width": 3.5, ' '"petal_length": 1.4, "petal_width": 0.2}'
    response = predict_handler({"body": raw}, None)
    assert response["statusCode"] == 200


def test_extra_whitespace_and_newlines_tolerated():
    raw = "\n\t  " + json.dumps({"instances": [BASE]}) + "  \n"
    assert predict_handler({"body": raw}, None)["statusCode"] == 200


# --------------------------------------------------------------------------- #
# Event shape compatibility
# --------------------------------------------------------------------------- #
def test_rest_api_v1_event_shape():
    event = {"httpMethod": "GET", "path": "/health"}
    assert lambda_handler(event, None)["statusCode"] == 200


def test_http_api_v2_event_shape():
    event = {"requestContext": {"http": {"method": "GET", "path": "/health"}}}
    assert lambda_handler(event, None)["statusCode"] == 200


def test_function_url_event_with_stage_prefixed_path():
    event = {"requestContext": {"http": {"method": "GET", "path": "/dev/health"}}}
    assert lambda_handler(event, None)["statusCode"] == 200


def test_router_defaults_to_predict_for_post():
    event = {
        "requestContext": {"http": {"method": "POST", "path": "/predict"}},
        "body": json.dumps({"instances": [BASE]}),
    }
    assert lambda_handler(event, None)["statusCode"] == 200


def test_malformed_request_context_does_not_crash_router():
    """A missing/odd requestContext must not raise before routing."""
    event = {"requestContext": None, "body": json.dumps(BASE)}
    assert lambda_handler(event, None)["statusCode"] == 200


def test_direct_dict_invocation_still_works():
    """Invoking the Lambda directly (no API Gateway) passes a bare dict."""
    assert predict_handler({"body": BASE}, None)["statusCode"] == 200


def test_bare_event_without_body_key_treated_as_payload():
    assert predict_handler(dict(BASE), None)["statusCode"] == 200


def test_health_handler_survives_garbage_event():
    assert health_handler({"body": "!!!"}, None)["statusCode"] == 200
