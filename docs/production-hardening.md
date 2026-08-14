# Production hardening

The base project deploys a model. This document covers what was added to make it
survive contact with real traffic: the failure modes it defends against, the
behaviour it guarantees, and the tests that hold that behaviour in place.

See also: [architecture](architecture.md) · [README](../README.md)

---

## The failure modes, and what handles each

| Failure mode | What happens without a guard | Defence | Tests |
|---|---|---|---|
| `NaN` / `Infinity` in a feature | Python's `json.loads` **accepts** these non-standard literals; scikit-learn then raises deep inside `predict` → opaque 500 | Rejected at validation with a 400 naming the field | `test_edge_cases_numeric.py` |
| `true` sent as a number | `bool` subclasses `int`, so `float(True) == 1.0` — silently scores a corrupt input | Booleans rejected explicitly | `test_edge_cases_numeric.py` |
| Unbounded batch | One request allocates gigabytes and OOMs the container, killing co-tenant requests | `MAX_BATCH_SIZE` → 413 | `test_edge_cases_numeric.py` |
| Multi-megabyte body | CPU and memory burned parsing before any check runs | Size checked on the **raw** body pre-parse → 413 | `test_edge_cases_numeric.py` |
| Out-of-distribution input | Model returns 99% confidence on nonsense — silent, unlogged, unalarmed | Z-score drift flagging + CloudWatch metric | `test_drift_and_confidence.py` |
| Concurrent cold start | `lru_cache` holds no lock while computing; N threads each deserialise the model, spiking memory | Double-checked locking in `registry` | `test_registry_concurrency.py` |
| Tampered model artifact | Loading a pickle is arbitrary code execution | `MODEL_SHA256` pin, refuse on mismatch | `test_registry_concurrency.py` |
| Invocation with ~0ms left | Guaranteed timeout: caller waits, you pay, no useful response | Time-budget guard → immediate 503 + `Retry-After` | `test_operations.py` |
| Keep-alive ping | Full inference runs on every scheduler ping | Warmup detected and short-circuited | `test_operations.py` |
| Unattributable error report | "It failed around 2pm" with no way to find the request | Correlation ID in logs, response body, and headers | `test_operations.py` |
| Typo in a Lambda env var | Container crashes on cold start; every request fails | Malformed config falls back to defaults | `test_stress_and_resilience.py` |
| Stack trace in the response | Internal detail (hostnames, credentials in DSNs) leaked to callers | Generic 500 body; detail only in logs, keyed by request ID | `test_operations.py` |
| Deeply nested JSON | `RecursionError` escapes as a 500 | Caught, returned as 400 | `test_edge_cases_payload.py` |

---

## Response contract

A successful prediction now carries quality signals alongside the answer:

```json
{
  "predictions": [
    {
      "class_id": 0,
      "class_name": "setosa",
      "confidence": 0.9808,
      "low_confidence": false,
      "probabilities": { "setosa": 0.9808, "versicolor": 0.0192, "virginica": 0.0 },
      "drift": { "drift_detected": false, "max_z_score": 1.346, "flagged_features": [] }
    }
  ],
  "model_version": "1.0.0",
  "summary": {
    "batch_size": 1,
    "low_confidence_count": 0,
    "confidence_threshold": 0.7,
    "instances_flagged": 0,
    "max_z_score": 1.346
  },
  "request_id": "d4f1..."
}
```

`low_confidence` and `drift` are **advisory** — the prediction is always
returned. A heuristic that silently drops legitimate traffic is worse than one
that annotates it and lets the caller decide.

### Status codes

| Code | `error` | Meaning | Retry? |
|---|---|---|---|
| 200 | — | Scored (possibly flagged) | — |
| 400 | `bad_request` | Malformed JSON or invalid feature values | No — fix the request |
| 413 | `payload_too_large` | Batch count or body size over the limit | No — split the batch |
| 503 | `model_unavailable` | Artifact missing or failed integrity check | Yes, `Retry-After: 5` |
| 503 | `insufficient_time_remaining` | Too little execution time left | Yes, `Retry-After: 1` |
| 500 | `internal_error` | Unexpected; details in logs under `request_id` | Yes, with backoff |

---

## Drift detection

`src/model.py` records per-feature `mean`, `std`, `min`, `max`, `p01`, `p99` of
the training set into the model artifact. At serving time `src/drift.py` computes
`|x − mean| / std` per feature and flags anything past `DRIFT_Z_THRESHOLD`
(default 6σ — deliberately permissive, to catch broken pipelines rather than
ordinary tail values).

This catches, in order of how often it actually happens:

1. **Unit errors** — millimetres where centimetres were expected. The smoke test
   demonstrates this: a ×10 input scores `max_z_score = 71.5`.
2. **Upstream pipeline breakage** — a column of zeros, or shifted column order.
3. **Genuine population drift** accumulating over months.

Alarm on the *rate* of `DriftFlaggedInstances`, not on individual events.

Degradation is graceful: a model artifact without `reference_stats` (trained
before this existed) reports `drift_detected: false` rather than erroring.

---

## Observability

**Structured logs** — every line is single-line JSON with `request_id`,
`cold_start`, `status_code`, and timing breakdown, queryable in CloudWatch Logs
Insights:

```
fields @timestamp, request_id, model_ms, batch_size
| filter status_code = 200 and instances_flagged > 0
| sort model_ms desc
```

**EMF metrics** — metrics are emitted by *printing a specially-shaped JSON line*
that CloudWatch parses asynchronously. No API call, so no added request latency
and no failure mode where the metrics backend takes down inference.

| Metric | Use |
|---|---|
| `Invocations`, `Errors` | Error rate; dimensioned by `error` code |
| `ColdStarts` | Cold-start ratio — the signal for provisioned concurrency |
| `ModelLatency` | Inference time alone, excluding parse/transport |
| `BatchSize` | Right-sizing memory and batch limits |
| `LowConfidencePredictions` | Model degradation |
| `DriftFlaggedInstances` | Input/population drift |

Correlation IDs are taken from `X-Request-Id` / `X-Correlation-Id` if the caller
supplies one (so their logs join to ours), else the Lambda request ID, else a
fresh UUID. Caller-supplied values are truncated to 128 chars so a hostile header
cannot bloat every log line.

---

## Configuration

Every knob is an environment variable, read through a helper that **falls back to
the default on malformed input** — a typo in a Lambda env var must never take the
service down at cold start.

| Variable | Default | Purpose |
|---|---|---|
| `MAX_BATCH_SIZE` | `500` | Max instances per request |
| `MAX_PAYLOAD_BYTES` | `1048576` | Max raw body size |
| `STRICT_SCHEMA` | `false` | Reject (vs ignore) unknown fields |
| `ALLOW_NUMERIC_STRINGS` | `false` | Accept `"5.1"` as well as `5.1` |
| `CONFIDENCE_THRESHOLD` | `0.70` | Below this → `low_confidence` |
| `DRIFT_Z_THRESHOLD` | `6.0` | Beyond this → drift flagged |
| `MIN_REMAINING_MILLIS` | `250` | Refuse work below this time budget |
| `MODEL_S3_URI` | — | Load artifact from S3 instead of the image |
| `MODEL_SHA256` | — | Pin the expected artifact hash |
| `METRICS_ENABLED` | `true` | Emit EMF metric lines |
| `LOG_LEVEL` | `INFO` | Log verbosity |

---

## Loading models from S3

Set `MODEL_S3_URI=s3://bucket/models/v3/model.joblib` to fetch at cold start
instead of baking the model into the image — this lets you ship a new model
without rebuilding and redeploying.

The download is written to a temp file and **atomically renamed**, so a container
that dies mid-download cannot leave a truncated artifact that poisons every later
invocation. It lands in `/tmp` (the only writable path in Lambda), which persists
across warm invocations, so the fetch happens once per container, not once per
request.

Pair it with `MODEL_SHA256` — an unpinned S3 load means anyone who can write to
that bucket achieves code execution in your runtime, because unpickling runs
arbitrary code.

---

## Test suite

184 tests, all runnable offline in seconds:

| File | Focus |
|---|---|
| `test_model.py` | Training accuracy, save/load round-trip |
| `test_inference.py` | Core prediction path and validation rules |
| `test_handler.py` | API Gateway event parsing, status codes |
| `test_api.py` | Local server, incl. parity with Lambda status codes |
| `test_edge_cases_numeric.py` | NaN/Inf, bools, nulls, precision, limits |
| `test_edge_cases_payload.py` | Malformed JSON, base64, unicode, event shapes |
| `test_drift_and_confidence.py` | Drift detection and confidence flagging |
| `test_registry_concurrency.py` | Concurrent loads, checksums, failure recovery |
| `test_operations.py` | Warmup, time budget, correlation IDs, metrics |
| `test_stress_and_resilience.py` | Batch scale, determinism, config robustness |

Two of these tests found real bugs during development and are worth calling out,
because they are the kind that only surface under load:

- **Batch error messages had no instance index.** In a 500-instance batch,
  `Feature 'sepal_length' is NaN` gave the caller no way to find the offending
  record. Errors now carry `Instance at index N`.
- **The log handler bound `sys.stdout` at construction.** The logger is built
  once per container and lives for its lifetime, so anything replacing
  `sys.stdout` afterwards left it writing to a dead stream — logs silently
  vanishing, the worst failure mode a logger has. It now resolves the stream at
  emit time.
