"""Numeric edge cases that break ML services in production.

Each test here corresponds to a real way a caller can send something that is
syntactically valid JSON but semantically dangerous for a model.
"""

from __future__ import annotations

import json
import os

import pytest

from src.handler import predict_handler
from src.validation import (
    PayloadTooLargeError,
    ValidationError,
    validate_instance,
    validate_payload,
)

BASE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def _with(**overrides):
    return {**BASE, **overrides}


# --------------------------------------------------------------------------- #
# Non-finite values
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_json_non_finite_literals_are_rejected(literal):
    """Python's json.loads accepts NaN/Infinity — the model does not.

    This is the highest-value edge case in the whole suite: `json.loads` parses
    these non-standard literals without complaint, so without an explicit guard
    they reach scikit-learn and surface as an opaque 500.
    """
    raw = json.dumps(BASE).replace("5.1", literal)
    response = predict_handler({"body": raw}, None)
    assert response["statusCode"] == 400
    assert json.loads(response["body"])["error"] == "bad_request"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_python_floats_rejected(value):
    with pytest.raises(ValidationError):
        validate_instance(_with(sepal_length=value))


def test_nan_error_message_is_actionable():
    with pytest.raises(ValidationError, match="NaN"):
        validate_instance(_with(sepal_width=float("nan")))


# --------------------------------------------------------------------------- #
# Type confusion
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", [True, False])
def test_booleans_are_rejected_not_coerced(value):
    """bool is a subclass of int, so float(True) == 1.0 silently succeeds."""
    with pytest.raises(ValidationError, match="boolean"):
        validate_instance(_with(petal_length=value))


def test_null_is_rejected_with_guidance():
    with pytest.raises(ValidationError, match="null"):
        validate_instance(_with(petal_width=None))


@pytest.mark.parametrize("value", [[1.0], {"v": 1.0}, (1.0,)])
def test_containers_rejected_where_scalar_expected(value):
    with pytest.raises(ValidationError, match="scalar"):
        validate_instance(_with(sepal_length=value))


def test_numeric_strings_rejected_by_default():
    with pytest.raises(ValidationError, match="string"):
        validate_instance(_with(sepal_length="5.1"))


def test_numeric_strings_accepted_when_explicitly_enabled():
    os.environ["ALLOW_NUMERIC_STRINGS"] = "true"
    vector = validate_instance(_with(sepal_length=" 5.1 "))
    assert vector[0] == pytest.approx(5.1)


def test_garbage_string_still_rejected_when_coercion_enabled():
    os.environ["ALLOW_NUMERIC_STRINGS"] = "true"
    with pytest.raises(ValidationError, match="must be a number"):
        validate_instance(_with(sepal_length="not-a-number"))


# --------------------------------------------------------------------------- #
# Magnitude and precision
# --------------------------------------------------------------------------- #
def test_extreme_but_finite_values_are_accepted():
    """Huge finite values must not error — they are flagged by drift instead.

    Rejecting them outright would drop legitimate (if unusual) traffic; the
    drift detector is the right place to raise the alarm.
    """
    vector = validate_instance(_with(sepal_length=1e300))
    assert vector[0] == 1e300


def test_denormal_and_zero_values_accepted():
    vector = validate_instance(
        {"sepal_length": 0.0, "sepal_width": 5e-324, "petal_length": -0.0, "petal_width": 1e-10}
    )
    assert vector[0] == 0.0


def test_integer_input_is_accepted():
    vector = validate_instance(
        {"sepal_length": 5, "sepal_width": 3, "petal_length": 1, "petal_width": 0}
    )
    assert vector == [5.0, 3.0, 1.0, 0.0]


def test_scientific_notation_accepted():
    vector = validate_instance(_with(sepal_length=5.1e0))
    assert vector[0] == pytest.approx(5.1)


def test_value_exceeding_float_range_is_rejected():
    """A JSON number too large for a float64 parses to inf and must be caught."""
    raw = '{"sepal_length": 1e400, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
    response = predict_handler({"body": raw}, None)
    assert response["statusCode"] == 400


# --------------------------------------------------------------------------- #
# Batch / payload limits
# --------------------------------------------------------------------------- #
def test_batch_size_limit_enforced():
    os.environ["MAX_BATCH_SIZE"] = "10"
    with pytest.raises(PayloadTooLargeError, match="exceeds the limit"):
        validate_payload({"instances": [BASE] * 11})


def test_batch_at_exactly_the_limit_is_allowed():
    os.environ["MAX_BATCH_SIZE"] = "10"
    vectors, report = validate_payload({"instances": [BASE] * 10})
    assert report["batch_size"] == 10
    assert len(vectors) == 10


def test_oversized_batch_returns_413_not_400():
    """413 lets a client distinguish 'too big, split it' from 'malformed'."""
    os.environ["MAX_BATCH_SIZE"] = "5"
    response = predict_handler({"body": json.dumps({"instances": [BASE] * 6})}, None)
    assert response["statusCode"] == 413
    assert json.loads(response["body"])["error"] == "payload_too_large"


def test_payload_byte_limit_enforced_before_parsing():
    os.environ["MAX_PAYLOAD_BYTES"] = "100"
    response = predict_handler({"body": json.dumps({"instances": [BASE] * 50})}, None)
    assert response["statusCode"] == 413


def test_first_bad_instance_in_large_batch_is_identified_by_index():
    instances = [BASE] * 5 + [_with(sepal_length=float("nan"))] + [BASE] * 5
    with pytest.raises(ValidationError, match="index 5"):
        validate_payload({"instances": instances})
