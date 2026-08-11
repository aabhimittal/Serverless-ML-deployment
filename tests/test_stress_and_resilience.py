"""Scale, determinism, and resource-safety characteristics.

Kept deliberately fast (seconds, not minutes) so they can run on every push —
a stress test that only runs nightly catches regressions a week late.
"""

from __future__ import annotations

import json
import os
import threading

import pytest

from src.handler import predict_handler
from src.inference import predict

BASE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


# --------------------------------------------------------------------------- #
# Batch scale
# --------------------------------------------------------------------------- #
def test_large_batch_at_the_default_limit_is_served():
    result = predict({"instances": [BASE] * 500})
    assert len(result["predictions"]) == 500
    assert result["summary"]["batch_size"] == 500


def test_batch_predictions_are_order_preserving():
    """Response order must match request order or callers cannot join results."""
    virginica = {
        "sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3
    }
    instances = [BASE, virginica, BASE, virginica]
    names = [p["class_name"] for p in predict({"instances": instances})["predictions"]]
    assert names == ["setosa", "virginica", "setosa", "virginica"]


def test_batch_result_matches_individual_results():
    """Batching must not change any individual prediction."""
    virginica = {
        "sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3
    }
    batched = predict({"instances": [BASE, virginica]})["predictions"]
    singles = [predict(instance)["predictions"][0] for instance in (BASE, virginica)]
    for from_batch, alone in zip(batched, singles, strict=True):
        assert from_batch["class_id"] == alone["class_id"]
        assert from_batch["confidence"] == pytest.approx(alone["confidence"], abs=1e-9)


def test_single_record_shorthand_matches_batch_of_one():
    assert (
        predict(BASE)["predictions"][0]["class_id"]
        == predict({"instances": [BASE]})["predictions"][0]["class_id"]
    )


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_predictions_are_deterministic_across_calls():
    """Identical input must give byte-identical output; otherwise caching, A/B
    comparison, and incident reproduction all become impossible."""
    first = predict({"instances": [BASE]})["predictions"][0]
    for _ in range(10):
        assert predict({"instances": [BASE]})["predictions"][0] == first


def test_response_is_stable_across_serialisation():
    payload = json.dumps({"instances": [BASE]})
    bodies = {predict_handler({"body": payload}, None)["body"] for _ in range(5)}
    # Only request_id varies; strip it before comparing.
    stripped = {json.dumps({k: v for k, v in json.loads(b).items() if k != "request_id"}) for b in bodies}
    assert len(stripped) == 1


# --------------------------------------------------------------------------- #
# Concurrency at the handler level
# --------------------------------------------------------------------------- #
def test_concurrent_requests_do_not_interfere():
    """Shared module-level state (the cached model) must be safe to read."""
    results: list[int] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    barrier = threading.Barrier(12)

    def worker():
        try:
            barrier.wait(timeout=10)
            response = predict_handler({"body": json.dumps({"instances": [BASE]})}, None)
            with lock:
                results.append(response["statusCode"])
        except BaseException as exc:  # noqa: BLE001
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, f"threads raised: {errors}"
    assert results == [200] * 12


def test_concurrent_mixed_valid_and_invalid_requests():
    """A malformed request must not corrupt state for a concurrent valid one."""
    outcomes: dict[str, list[int]] = {"good": [], "bad": []}
    lock = threading.Lock()

    def worker(index: int):
        good = index % 2 == 0
        body = json.dumps({"instances": [BASE]}) if good else "{malformed"
        status = predict_handler({"body": body}, None)["statusCode"]
        with lock:
            outcomes["good" if good else "bad"].append(status)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert set(outcomes["good"]) == {200}
    assert set(outcomes["bad"]) == {400}


# --------------------------------------------------------------------------- #
# Repeated invocation (warm-container simulation)
# --------------------------------------------------------------------------- #
def test_many_sequential_invocations_stay_correct():
    """Simulates a warm container serving a long stream of requests."""
    event = {"body": json.dumps({"instances": [BASE]})}
    for _ in range(200):
        assert predict_handler(event, None)["statusCode"] == 200


def test_alternating_success_and_failure_does_not_degrade():
    """An error must leave no residue that affects the next request."""
    good = {"body": json.dumps({"instances": [BASE]})}
    bad = {"body": "{malformed"}
    for _ in range(50):
        assert predict_handler(good, None)["statusCode"] == 200
        assert predict_handler(bad, None)["statusCode"] == 400
    assert predict_handler(good, None)["statusCode"] == 200


# --------------------------------------------------------------------------- #
# Configuration robustness
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MAX_BATCH_SIZE", "not-a-number"),
        ("MAX_BATCH_SIZE", "-5"),
        ("MAX_BATCH_SIZE", "0"),
        ("MAX_PAYLOAD_BYTES", ""),
        ("CONFIDENCE_THRESHOLD", "abc"),
        ("CONFIDENCE_THRESHOLD", "nan"),
        ("DRIFT_Z_THRESHOLD", "inf"),
        ("MIN_REMAINING_MILLIS", "xyz"),
    ],
)
def test_malformed_config_falls_back_to_defaults(name, value):
    """A typo in a Lambda env var must never take the service down."""
    os.environ[name] = value
    assert predict_handler({"body": json.dumps({"instances": [BASE]})}, None)["statusCode"] == 200


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "on"])
def test_boolean_env_vars_accept_common_spellings(value):
    os.environ["STRICT_SCHEMA"] = value
    from src import config

    assert config.strict_schema() is True


@pytest.mark.parametrize("value", ["false", "0", "no", "off", "", "garbage"])
def test_boolean_env_vars_default_false_for_anything_else(value):
    os.environ["STRICT_SCHEMA"] = value
    from src import config

    assert config.strict_schema() is False
