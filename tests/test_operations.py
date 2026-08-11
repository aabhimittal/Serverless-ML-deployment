"""Operational behaviour: warmup, time budgets, correlation IDs, observability.

These are the behaviours that only matter once the thing is actually deployed —
and that are therefore the least likely to be covered by a model-focused test
suite.
"""

from __future__ import annotations

import json
import os

import pytest

from src import observability
from src.handler import health_handler, lambda_handler, predict_handler
from tests.conftest import FakeLambdaContext

BASE = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}


def _body(payload=None) -> dict:
    return {"body": json.dumps(payload or {"instances": [BASE]})}


# --------------------------------------------------------------------------- #
# Warmup pings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "event",
    [
        {"source": "serverless-plugin-warmup"},
        {"warmer": True},
        {"source": "aws.events", "detail-type": "Scheduled Event"},
        {"detail-type": "Scheduled Event"},
    ],
)
def test_warmup_pings_answered_without_inference(event):
    response = predict_handler(event, None)
    assert response["statusCode"] == 200
    assert json.loads(response["body"])["status"] == "warm"


def test_warmup_ping_routed_correctly_by_the_router():
    response = lambda_handler({"warmer": True}, None)
    assert json.loads(response["body"])["status"] == "warm"


def test_warmup_works_even_when_model_is_missing(tmp_path):
    """A keep-alive ping must not fail just because the artifact is absent."""
    from src import config, registry

    config.MODEL_PATH = tmp_path / "absent.joblib"
    registry.reset()
    assert predict_handler({"warmer": True}, None)["statusCode"] == 200


def test_real_request_is_not_mistaken_for_a_warmup():
    assert predict_handler(_body(), None)["statusCode"] == 200


def test_payload_containing_source_field_is_not_a_warmup():
    """A user payload with an unrelated 'source' value must still be scored."""
    event = {"body": json.dumps({**BASE, "source": "my-app"})}
    assert predict_handler(event, None)["statusCode"] == 200


# --------------------------------------------------------------------------- #
# Time budget
# --------------------------------------------------------------------------- #
def test_request_refused_when_almost_no_time_remains():
    """Better an immediate retryable 503 than a guaranteed timeout."""
    context = FakeLambdaContext(remaining_ms=10)
    response = predict_handler(_body(), context)
    assert response["statusCode"] == 503
    assert json.loads(response["body"])["error"] == "insufficient_time_remaining"


def test_503_from_time_budget_includes_retry_after():
    response = predict_handler(_body(), FakeLambdaContext(remaining_ms=10))
    assert response["headers"]["Retry-After"] == "1"


def test_request_served_when_ample_time_remains():
    assert predict_handler(_body(), FakeLambdaContext(remaining_ms=30_000))["statusCode"] == 200


def test_time_budget_threshold_is_configurable():
    os.environ["MIN_REMAINING_MILLIS"] = "5000"
    response = predict_handler(_body(), FakeLambdaContext(remaining_ms=1000))
    assert response["statusCode"] == 503


def test_missing_context_does_not_block_requests():
    """Local runs and direct invocations have no Lambda context object."""
    assert predict_handler(_body(), None)["statusCode"] == 200


def test_broken_context_does_not_break_the_request():
    class BrokenContext:
        def get_remaining_time_in_millis(self):
            raise RuntimeError("runtime API unavailable")

    assert predict_handler(_body(), BrokenContext())["statusCode"] == 200


# --------------------------------------------------------------------------- #
# Correlation IDs
# --------------------------------------------------------------------------- #
def test_client_request_id_header_is_honoured():
    event = {**_body(), "headers": {"X-Request-Id": "client-abc-123"}}
    response = predict_handler(event, None)
    assert response["headers"]["X-Request-Id"] == "client-abc-123"
    assert json.loads(response["body"])["request_id"] == "client-abc-123"


def test_request_id_header_lookup_is_case_insensitive():
    event = {**_body(), "headers": {"x-correlation-id": "lower-case-header"}}
    assert predict_handler(event, None)["headers"]["X-Request-Id"] == "lower-case-header"


def test_lambda_request_id_used_when_no_header():
    context = FakeLambdaContext(aws_request_id="lambda-req-999")
    assert predict_handler(_body(), context)["headers"]["X-Request-Id"] == "lambda-req-999"


def test_request_id_generated_when_nothing_available():
    request_id = predict_handler(_body(), None)["headers"]["X-Request-Id"]
    assert request_id and len(request_id) > 8


def test_oversized_request_id_header_is_truncated():
    """A hostile header must not bloat every log line for the request."""
    event = {**_body(), "headers": {"X-Request-Id": "A" * 5000}}
    assert len(predict_handler(event, None)["headers"]["X-Request-Id"]) <= 128


def test_error_responses_also_carry_the_request_id():
    event = {"body": "{bad json", "headers": {"X-Request-Id": "trace-me"}}
    response = predict_handler(event, None)
    assert response["headers"]["X-Request-Id"] == "trace-me"
    assert json.loads(response["body"])["request_id"] == "trace-me"


def test_non_string_header_values_do_not_crash():
    event = {**_body(), "headers": {"X-Request-Id": 12345}}
    assert predict_handler(event, None)["statusCode"] == 200


# --------------------------------------------------------------------------- #
# Cold start attribution
# --------------------------------------------------------------------------- #
def test_cold_start_reported_once_then_cleared():
    observability.reset_cold_start()
    first = json.loads(health_handler({}, None)["body"])
    second = json.loads(health_handler({}, None)["body"])
    assert first["cold_start"] is True
    assert second["cold_start"] is False


def test_cold_start_cleared_even_when_the_request_fails():
    observability.reset_cold_start()
    predict_handler({"body": "{bad"}, None)
    assert observability.is_cold_start() is False


# --------------------------------------------------------------------------- #
# Metrics and structured logs
# --------------------------------------------------------------------------- #
def test_emf_metrics_are_emitted_in_cloudwatch_format(capsys):
    os.environ["METRICS_ENABLED"] = "true"
    predict_handler(_body(), None)
    emf_lines = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{") and '"_aws"' in line
    ]
    assert emf_lines, "no EMF metric line emitted"
    document = emf_lines[0]
    assert document["_aws"]["CloudWatchMetrics"][0]["Namespace"]
    assert document["Invocations"] == 1
    assert "ModelLatency" in document


def test_error_metrics_are_labelled_by_error_code(capsys):
    os.environ["METRICS_ENABLED"] = "true"
    predict_handler({"body": "{bad"}, None)
    out = capsys.readouterr().out
    assert '"Errors"' in out
    assert "bad_request" in out


def test_metrics_can_be_disabled(capsys):
    os.environ["METRICS_ENABLED"] = "false"
    predict_handler(_body(), None)
    assert '"_aws"' not in capsys.readouterr().out


def test_metric_emission_never_breaks_a_request(monkeypatch):
    os.environ["METRICS_ENABLED"] = "true"

    def explode(*args, **kwargs):
        raise RuntimeError("stdout is gone")

    monkeypatch.setattr("builtins.print", explode)
    assert predict_handler(_body(), None)["statusCode"] == 200


def test_structured_log_is_valid_json(capsys):
    observability.log("info", "test message", request_id="abc", custom_field=42)
    line = capsys.readouterr().out.strip().splitlines()[-1]
    record = json.loads(line)
    assert record["message"] == "test message"
    assert record["request_id"] == "abc"
    assert record["custom_field"] == 42
    assert record["level"] == "INFO"


def test_logging_survives_unserialisable_fields(capsys):
    class Unserialisable:
        def __repr__(self):
            return "<obj>"

    observability.log("info", "with object", value=Unserialisable())
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["message"] == "with object"


def test_timed_records_positive_duration():
    store: dict[str, float] = {}
    with observability.timed(store, "work_ms"):
        sum(range(1000))
    assert store["work_ms"] >= 0


# --------------------------------------------------------------------------- #
# Error hygiene
# --------------------------------------------------------------------------- #
def test_internal_errors_do_not_leak_exception_details(monkeypatch):
    """Stack-trace text in a public response is an information leak."""
    def explode(*args, **kwargs):
        raise RuntimeError("secret internal detail: db://user:password@host")

    monkeypatch.setattr("src.handler.predict", explode)
    response = predict_handler(_body(), None)
    assert response["statusCode"] == 500
    body = json.loads(response["body"])
    assert "password" not in body["message"]
    assert body["request_id"]


def test_responses_are_not_cached_by_intermediaries():
    assert predict_handler(_body(), None)["headers"]["Cache-Control"] == "no-store"


def test_cors_header_present_on_success_and_error():
    for event in [_body(), {"body": "{bad"}]:
        assert predict_handler(event, None)["headers"]["Access-Control-Allow-Origin"] == "*"


def test_health_reports_unhealthy_when_model_missing(tmp_path):
    from src import config, registry

    config.MODEL_PATH = tmp_path / "gone.joblib"
    registry.reset()
    response = health_handler({}, None)
    assert response["statusCode"] == 503
    assert json.loads(response["body"])["status"] == "unhealthy"
    assert response["headers"]["Retry-After"] == "5"


def test_health_check_actually_scores_the_model(monkeypatch):
    """A model that loads but cannot predict must fail the health check."""
    model = __import__("src.registry", fromlist=["get_model"]).get_model()

    def broken_predict(*args, **kwargs):
        raise RuntimeError("estimator is corrupt")

    monkeypatch.setattr(model, "predict", broken_predict)
    assert health_handler({}, None)["statusCode"] == 503
