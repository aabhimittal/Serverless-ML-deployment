"""Drift detection and confidence reporting.

These cover the *silent* failure mode: the service returns 200 with a confident
answer that happens to be meaningless because the input looks nothing like the
training data.
"""

from __future__ import annotations

import json
import os

import pytest

from src import drift
from src.handler import predict_handler
from src.inference import predict
from src.registry import get_model

BASE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}

# Millimetres instead of centimetres — the classic unit error.
UNIT_ERROR = {k: v * 10 for k, v in BASE.items()}


def _reference():
    return get_model().metadata_["reference_stats"]


# --------------------------------------------------------------------------- #
# Reference statistics
# --------------------------------------------------------------------------- #
def test_reference_stats_are_baked_into_the_artifact():
    stats = _reference()
    assert set(stats) == set(BASE)
    for feature_stats in stats.values():
        assert {"mean", "std", "min", "max", "p01", "p99"} <= set(feature_stats)


def test_reference_stats_are_finite_and_sane():
    for name, s in _reference().items():
        assert s["min"] <= s["mean"] <= s["max"], name
        assert s["std"] >= 0, name


# --------------------------------------------------------------------------- #
# Detection behaviour
# --------------------------------------------------------------------------- #
def test_in_distribution_input_is_not_flagged():
    report = drift.score_instance([5.1, 3.5, 1.4, 0.2], _reference())
    assert report["drift_detected"] is False
    assert report["flagged_features"] == []


def test_unit_error_is_flagged():
    """Sending millimetres where centimetres are expected must be caught."""
    report = drift.score_instance(list(UNIT_ERROR.values()), _reference())
    assert report["drift_detected"] is True
    assert report["max_z_score"] > 6


def test_flagged_feature_reports_actionable_detail():
    report = drift.score_instance([500.0, 3.5, 1.4, 0.2], _reference())
    flagged = report["flagged_features"][0]
    assert flagged["feature"] == "sepal_length"
    assert flagged["value"] == 500.0
    assert len(flagged["training_range"]) == 2


def test_drift_threshold_is_configurable():
    os.environ["DRIFT_Z_THRESHOLD"] = "0.001"
    report = drift.score_instance([5.9, 3.5, 1.4, 0.2], _reference())
    assert report["drift_detected"] is True


def test_missing_reference_stats_degrade_gracefully():
    """A model trained before drift stats existed must still serve."""
    for reference in (None, {}):
        report = drift.score_instance([5.1, 3.5, 1.4, 0.2], reference)
        assert report["drift_detected"] is False
        assert report["max_z_score"] is None


def test_zero_variance_feature_does_not_divide_by_zero():
    """A constant training feature would otherwise produce inf/NaN z-scores."""
    reference = {"sepal_length": {"mean": 5.0, "std": 0.0, "min": 5.0, "max": 5.0}}
    report = drift.score_instance([5.5, 3.5, 1.4, 0.2], reference)
    assert report["max_z_score"] is not None
    assert report["max_z_score"] == report["max_z_score"]  # not NaN


def test_extreme_value_produces_finite_z_score():
    report = drift.score_instance([1e300, 3.5, 1.4, 0.2], _reference())
    assert report["drift_detected"] is True
    assert report["max_z_score"] != float("inf")


def test_summarise_aggregates_batch_reports():
    reports = [
        {"drift_detected": False, "max_z_score": 0.5},
        {"drift_detected": True, "max_z_score": 12.0},
    ]
    summary = drift.summarise(reports)
    assert summary["instances_flagged"] == 1
    assert summary["max_z_score"] == 12.0


def test_summarise_handles_empty_and_null_scores():
    assert drift.summarise([])["max_z_score"] is None
    assert drift.summarise([{"drift_detected": False, "max_z_score": None}])["max_z_score"] is None


# --------------------------------------------------------------------------- #
# End-to-end through the API
# --------------------------------------------------------------------------- #
def test_drift_surfaces_in_the_http_response():
    response = predict_handler({"body": json.dumps({"instances": [UNIT_ERROR]})}, None)
    body = json.loads(response["body"])
    assert response["statusCode"] == 200  # advisory, not fatal
    assert body["summary"]["instances_flagged"] == 1
    assert body["predictions"][0]["drift"]["drift_detected"] is True


def test_drifted_request_still_returns_a_prediction():
    """Flagging must never withhold the answer — callers decide what to do."""
    result = predict({"instances": [UNIT_ERROR]})
    assert result["predictions"][0]["class_name"] in {"setosa", "versicolor", "virginica"}


def test_mixed_batch_flags_only_the_bad_instance():
    result = predict({"instances": [BASE, UNIT_ERROR, BASE]})
    flags = [p["drift"]["drift_detected"] for p in result["predictions"]]
    assert flags == [False, True, False]
    assert result["summary"]["instances_flagged"] == 1


# --------------------------------------------------------------------------- #
# Confidence
# --------------------------------------------------------------------------- #
def test_confident_prediction_not_flagged_low_confidence():
    result = predict({"instances": [BASE]})
    prediction = result["predictions"][0]
    assert prediction["confidence"] > 0.7
    assert prediction["low_confidence"] is False


def test_low_confidence_flagged_when_threshold_raised():
    """Threshold of 1.0 means nothing can ever clear it."""
    os.environ["CONFIDENCE_THRESHOLD"] = "1.0"
    result = predict({"instances": [BASE]})
    assert result["predictions"][0]["low_confidence"] is True
    assert result["summary"]["low_confidence_count"] == 1


def test_confidence_flagging_can_be_disabled():
    os.environ["CONFIDENCE_THRESHOLD"] = "0"
    result = predict({"instances": [BASE]})
    assert result["predictions"][0]["low_confidence"] is False


def test_probabilities_sum_to_one_and_match_confidence():
    result = predict({"instances": [BASE, UNIT_ERROR]})
    for prediction in result["predictions"]:
        probs = prediction["probabilities"]
        assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
        assert prediction["confidence"] == pytest.approx(max(probs.values()), abs=1e-4)


def test_malformed_threshold_env_falls_back_to_default():
    """A typo'd env var must not take the service down at cold start."""
    os.environ["CONFIDENCE_THRESHOLD"] = "not-a-number"
    result = predict({"instances": [BASE]})
    assert result["summary"]["confidence_threshold"] == 0.70
