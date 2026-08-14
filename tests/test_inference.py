"""Tests for the transport-agnostic inference layer."""

from __future__ import annotations

import pytest

from src import inference
from src.inference import ValidationError, parse_instances, predict

# A textbook setosa measurement.
SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def test_predict_single_record_shorthand():
    result = predict(SETOSA)
    assert len(result["predictions"]) == 1
    pred = result["predictions"][0]
    assert pred["class_name"] == "setosa"
    assert 0.0 <= pred["confidence"] <= 1.0
    # Probabilities sum to ~1.
    assert abs(sum(pred["probabilities"].values()) - 1.0) < 1e-3


def test_predict_batch_instances():
    result = predict({"instances": [SETOSA, SETOSA]})
    assert len(result["predictions"]) == 2


def test_missing_feature_rejected():
    bad = {k: v for k, v in SETOSA.items() if k != "petal_width"}
    with pytest.raises(ValidationError, match="missing required feature"):
        parse_instances(bad)


def test_non_numeric_feature_rejected():
    bad = {**SETOSA, "sepal_length": "not-a-number"}
    with pytest.raises(ValidationError, match="must be a number"):
        parse_instances(bad)


def test_empty_instances_rejected():
    with pytest.raises(ValidationError, match="non-empty"):
        parse_instances({"instances": []})


def test_get_model_is_cached():
    from src import registry

    registry.reset()
    first = inference.get_model()
    second = inference.get_model()
    assert first is second
