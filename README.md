# Serverless ML Deployment

Deploy a machine-learning model as a **pay-per-request, auto-scaling inference
API** with zero servers to manage. This repo is a complete, runnable reference
implementation: it trains a scikit-learn classifier, wraps it in an AWS Lambda
handler, and ships it behind an HTTP API using infrastructure-as-code — with a
local dev server, tests, and CI so you can run the whole thing on your laptop
before you ever touch AWS.

```
        ┌────────────┐   POST /predict    ┌──────────────┐    invoke     ┌───────────────────┐
 client │  HTTP call │ ─────────────────► │  HTTP API    │ ────────────► │  AWS Lambda        │
        └────────────┘   JSON features     │ (API Gateway)│               │  (container image) │
                                           └──────────────┘               │  ┌──────────────┐  │
                                                                          │  │ model.joblib │  │
        ◄───────────────────────────────────────────────────────────────  │  └──────────────┘  │
                       JSON predictions + probabilities                    └───────────────────┘
```

**Why serverless for ML inference?** No idle servers to pay for or patch, it
scales from zero to thousands of concurrent requests automatically, and you pay
only for the milliseconds you actually compute. The trade-off is *cold starts*
(the first request after idle has to spin up a container and load the model) —
this project is structured to minimise that (model cached in-process, baked into
the image).

---

## Table of contents

- [What's in the box](#whats-in-the-box)
- [Quickstart (60 seconds, no AWS)](#quickstart-60-seconds-no-aws)
- [Step-by-step: end-to-end implementation](#step-by-step-end-to-end-implementation)
  - [Step 1 — Train the model](#step-1--train-the-model)
  - [Step 2 — Understand the inference layer](#step-2--understand-the-inference-layer)
  - [Step 3 — The Lambda handler](#step-3--the-lambda-handler)
  - [Step 4 — Run it locally](#step-4--run-it-locally)
  - [Step 5 — Test everything](#step-5--test-everything)
  - [Step 5b — What the hardening defends against](#step-5b--what-the-hardening-actually-defends-against)
  - [Step 6 — Package as a container image](#step-6--package-as-a-container-image)
  - [Step 7 — Deploy to AWS](#step-7--deploy-to-aws)
  - [Step 8 — Call the live endpoint](#step-8--call-the-live-endpoint)
  - [Step 8b — Operate it](#step-8b--operate-it)
  - [Step 9 — CI/CD](#step-9--cicd)
  - [Step 10 — Clean up](#step-10--clean-up)
- [The API](#the-api)
- [Project layout](#project-layout)
- [Design decisions & FAQ](#design-decisions--faq)

---

## What's in the box

| Concern | Choice | Why |
|---|---|---|
| Model | scikit-learn logistic regression on Iris | Tiny and fast, so the focus stays on *deployment* mechanics |
| Packaging | Docker **container image** Lambda | scikit-learn's deps blow past the 250 MB zip limit; images allow up to 10 GB |
| Infra-as-code | Serverless Framework **and** AWS SAM | Pick whichever your team already uses — both are provided |
| HTTP front door | API Gateway **HTTP API** | Cheaper and lower-latency than REST API for this use case |
| Local dev | FastAPI + Uvicorn | Runs the *exact same* inference code as Lambda |
| Tests | pytest | 184 tests: model, inference, handler, API, plus industrial edge cases |
| CI/CD | GitHub Actions | Lint → train → test → build on every push |

Beyond the basic deploy, the service is hardened for real traffic: strict input
validation (NaN/boolean/oversized-batch rejection), **input drift detection**,
confidence flagging, thread-safe model loading, artifact integrity pinning,
warmup handling, a Lambda time-budget guard, and structured logs + CloudWatch
metrics. See **[docs/production-hardening.md](docs/production-hardening.md)**.

---

## Quickstart (60 seconds, no AWS)

```bash
pip install -r requirements.txt   # or: make install
python -m src.train               # train + save model/model.joblib   (make train)
python scripts/smoke_test.py      # invoke the Lambda handler offline  (make smoke)
```

Expected tail of the smoke test:

```json
POST /predict -> 200
{
  "predictions": [
    { "class_name": "setosa", "confidence": 0.98, "probabilities": { ... } }
  ],
  "model_version": "1.0.0"
}
```

That output came from the **real Lambda handler** (`src/handler.py`) — the same
function AWS will invoke — just called locally with a synthetic API Gateway
event. If this works, the rest is deployment plumbing.

---

## Step-by-step: end-to-end implementation

This is the narrated tour. Each step maps to real files you can open and modify.

### Step 1 — Train the model

`src/model.py` builds a scikit-learn **Pipeline** (`StandardScaler` →
`LogisticRegression`). Bundling preprocessing *into* the model matters: the exact
same scaling is applied at training and serving time, so there's no way for
serving-time preprocessing to drift from what the model was trained on.

```bash
python -m src.train
# Trained on 120 samples, evaluated on 30.
# Hold-out accuracy: 0.933
# Saved model artifact to: model/model.joblib
```

The trained pipeline carries a `metadata_` dict (version, feature names, test
accuracy) so the serving layer can report *which* model answered a request — the
first thing you'll want when debugging a bad prediction in production.

> The artifact (`model/model.joblib`) is git-ignored. Models are build outputs,
> not source — CI and the Docker build regenerate it. For real projects, version
> models in a model registry or S3 with immutable versioning.

### Step 2 — Understand the inference layer

`src/inference.py` is deliberately **transport-agnostic** — it knows nothing
about HTTP, Lambda, or API Gateway. It takes a plain dict and returns a plain
dict. Two things earn their keep here:

1. **`get_model()` is `@lru_cache`d.** The model is deserialised once per process.
   On a warm Lambda container, subsequent invocations reuse the in-memory model —
   this is the single biggest lever on per-request latency.
2. **Strict validation.** `parse_instances()` checks every feature is present and
   numeric, raising `ValidationError` (→ HTTP 400) rather than letting a malformed
   request reach the model and produce a confusing 500.

Because this layer is pure Python in/out, it's reused *verbatim* by both the
Lambda handler and the local FastAPI server, and it's trivial to unit-test.

### Step 3 — The Lambda handler

`src/handler.py` is the only file that knows about AWS. Its whole job is
translation: parse the API Gateway event → call `inference.predict()` → map the
result (or any error) to an HTTP status code and JSON body.

- `predict_handler` — `POST /predict`
- `health_handler` — `GET /health` (confirms the model loads; use it as a
  readiness probe)
- `lambda_handler` — a router that dispatches to the two above, for when a single
  Lambda backs multiple routes (used by the container `CMD`)

It handles the real-world event shapes you'll actually receive: REST API v1
(`httpMethod`/`path`), HTTP API v2 / Function URLs (`requestContext.http`),
base64-encoded bodies, and direct dict invocations from tests.

### Step 4 — Run it locally

Two ways to exercise the code without AWS:

**A. FastAPI server** (interactive, with auto-generated OpenAPI docs):

```bash
uvicorn src.api:app --reload --port 8000   # or: make serve
# open http://localhost:8000/docs
curl -s localhost:8000/predict -X POST -H 'content-type: application/json' \
  -d '{"instances":[{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}]}'
```

`src/api.py` calls the same `inference.predict()` as Lambda, so what you test
locally is what runs in production.

**B. The Lambda container, locally** (highest fidelity — the actual runtime):

```bash
make docker-build
make docker-run          # exposes the Lambda Runtime Interface Emulator on :9000
curl -s "http://localhost:9000/2015-03-31/functions/function/invocations" \
  -d '{"body":"{\"instances\":[{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}]}"}'
```

### Step 5 — Test everything

```bash
pytest        # or: make test
```

184 tests run offline in seconds. The first four files cover the happy path per
layer; the rest cover the ways production actually breaks:

| File | Covers |
|---|---|
| `tests/test_model.py` | training accuracy, save/load round-trip, missing-artifact error |
| `tests/test_inference.py` | validation rules, batch vs single, probability outputs, caching |
| `tests/test_handler.py` | API Gateway event parsing, status codes, error mapping |
| `tests/test_api.py` | the FastAPI endpoints, and parity with Lambda status codes |
| `tests/test_edge_cases_numeric.py` | `NaN`/`Infinity`, booleans, `null`, precision, batch limits |
| `tests/test_edge_cases_payload.py` | malformed JSON, base64, unicode, JSON bombs, event shapes |
| `tests/test_drift_and_confidence.py` | out-of-distribution detection, confidence flagging |
| `tests/test_registry_concurrency.py` | concurrent cold starts, checksums, failure recovery |
| `tests/test_operations.py` | warmup pings, time budget, correlation IDs, metrics, error hygiene |
| `tests/test_stress_and_resilience.py` | batch scale, determinism, malformed-config robustness |

`tests/conftest.py` trains a fresh throwaway model into a temp dir and points the
stack at it via `MODEL_PATH`, so tests never depend on a committed artifact. It
also clears every tunable env var between tests, so a test that changes a limit
cannot leak that setting into an unrelated one.

### Step 5b — What the hardening actually defends against

The interesting tests are the ones encoding a failure mode you would otherwise
only discover in production. A few worth understanding:

**`NaN` is valid JSON to Python.** `json.loads('{"x": NaN}')` succeeds — the
literal is non-standard but Python accepts it. Without an explicit guard it flows
into scikit-learn and surfaces as an opaque 500. We reject it at the edge:

```bash
curl -s localhost:8000/predict -X POST -H 'content-type: application/json' \
  -d '{"sepal_length": NaN, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
# 400: Instance at index 0: Feature 'sepal_length' is NaN. ...
```

**`True` is a number in Python.** `bool` subclasses `int`, so `float(True)` is
`1.0` — a boolean in a float field silently scores as 1.0 instead of erroring.
Rejected explicitly.

**Confident predictions on garbage input.** A classifier returns 99% confidence
on data unlike anything it was trained on, and nothing errors. `src/drift.py`
compares each input against training-set statistics baked into the artifact and
flags outliers. The classic case is a unit error — send millimetres instead of
centimetres and you get `max_z_score: 71.5`, flagged, while still receiving the
prediction:

```bash
python scripts/smoke_test.py   # exercises exactly this, plus 7 other paths
```

**Concurrent cold starts load the model twice.** `functools.lru_cache` caches the
result but takes no lock while computing it, so simultaneous first-callers each
deserialise the model — doubling peak memory exactly when a cold container is
closest to its ceiling. `src/registry.py` uses double-checked locking; the test
fires 16 threads through a barrier and asserts the artifact loads exactly once.

**A typo'd env var shouldn't cause an outage.** `MAX_BATCH_SIZE=abc` falls back
to the default instead of raising at cold start and failing every request.

Full table of failure modes and defences:
**[docs/production-hardening.md](docs/production-hardening.md)**.

### Step 6 — Package as a container image

`Dockerfile` starts from AWS's official `public.ecr.aws/lambda/python:3.12` base
(the AL2023-based image — its newer glibc has prebuilt numpy/scikit-learn wheels,
avoiding a from-source build), installs the *runtime-only* deps
(`requirements-lambda.txt` — no test/dev bloat),
copies the code, and **bakes a freshly trained model into the image**. A
self-contained image means no S3 fetch on cold start.

```bash
docker build -t serverless-ml .
```

> **Zip vs image:** you *can* deploy Lambda as a zip, but scikit-learn + scipy +
> numpy exceed the 250 MB unzipped limit. Container images (up to 10 GB) are the
> pragmatic choice for ML runtimes, which is why this repo standardises on them.

### Step 7 — Deploy to AWS

**Prerequisites:** an AWS account, credentials configured (`aws configure`, SSO,
or env vars), and Docker running. Both tools below build the image, push it to a
managed ECR repository, and wire up Lambda + HTTP API for you.

**Option A — Serverless Framework** (`serverless.yml`):

```bash
npx serverless deploy --stage dev
# ... endpoints:
#   POST - https://abc123.execute-api.us-east-1.amazonaws.com/predict
#   GET  - https://abc123.execute-api.us-east-1.amazonaws.com/health
```

**Option B — AWS SAM** (`template.yaml`):

```bash
sam build
sam deploy --guided        # first time; writes samconfig.toml for next time
```

Both provision the same architecture: two Lambda functions (predict + health)
fronted by an HTTP API. Pick the one your team already standardises on.

### Step 8 — Call the live endpoint

```bash
API=https://abc123.execute-api.us-east-1.amazonaws.com   # from the deploy output

curl -s "$API/health"

curl -s "$API/predict" -X POST -H 'content-type: application/json' \
  -d '{"instances":[
        {"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2},
        {"sepal_length":6.7,"sepal_width":3.0,"petal_length":5.2,"petal_width":2.3}
      ]}'
```

### Step 8b — Operate it

Every invocation emits a single-line JSON log and a CloudWatch **EMF** metric
document. EMF means metrics are extracted from a printed log line rather than an
API call, so they add no request latency and cannot fail the request.

Query logs in CloudWatch Logs Insights:

```
fields @timestamp, request_id, model_ms, batch_size, instances_flagged
| filter status_code = 200 and instances_flagged > 0
| sort @timestamp desc
```

Metrics worth alarming on:

| Metric | Alarm when | Because |
|---|---|---|
| `Errors` (dim: `error`) | rate climbs | dimensioned by error code, so you see *which* failure |
| `DriftFlaggedInstances` | rate climbs | upstream pipeline broke, or the population moved |
| `LowConfidencePredictions` | rate climbs | the model is degrading against live data |
| `ColdStarts` | ratio is high | consider provisioned concurrency |
| `ModelLatency` | p99 grows | inference time alone, excluding transport |

Tune behaviour without a code change — every knob is an environment variable
(defaults in `src/config.py`, wired in `serverless.yml` / `template.yaml`):

```bash
MAX_BATCH_SIZE=100          # cap instances per request
CONFIDENCE_THRESHOLD=0.85   # stricter low-confidence flagging
DRIFT_Z_THRESHOLD=4.0       # more sensitive drift detection
STRICT_SCHEMA=true          # reject unknown fields instead of ignoring them
```

To ship a new model **without rebuilding the image**, point the function at S3
and pin the artifact hash (an unpinned pickle load is arbitrary code execution):

```bash
MODEL_S3_URI=s3://my-bucket/models/v3/model.joblib
MODEL_SHA256=<sha256 of the artifact>
```

### Step 9 — CI/CD

`.github/workflows/ci.yml` runs on every push: **lint → train → test → smoke
test → build the Docker image**. It's the same sequence as the Quickstart, so a
green build means the deployable artifact actually works.

`.github/workflows/deploy.yml` is a manual (`workflow_dispatch`) deploy that
assumes an AWS role via OIDC. It's guarded to stay dormant until you set the
`AWS_DEPLOY_ROLE_ARN` repository variable — no secrets required to merge this
repo, and no accidental deploys.

### Step 10 — Clean up

Serverless infrastructure still costs money if you leave it running (mostly the
ECR image storage here). Tear it down when you're done:

```bash
npx serverless remove          # Option A
# or
sam delete                     # Option B
```

---

## The API

### `POST /predict`

Request — batch form (preferred):

```json
{ "instances": [
    { "sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2 }
] }
```

Single-record shorthand (the whole body is one instance) also works:

```json
{ "sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2 }
```

Response `200`:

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
returned so the caller decides what to do with a flagged result.

| Code | `error` | Meaning | Retry? |
|---|---|---|---|
| 400 | `bad_request` | Malformed JSON, or invalid feature values (missing, `null`, `NaN`, boolean, string) | No |
| 413 | `payload_too_large` | Batch count or body size over the limit | No — split the batch |
| 503 | `model_unavailable` | Artifact missing or failed its integrity check | Yes, `Retry-After: 5` |
| 503 | `insufficient_time_remaining` | Too little Lambda time left to serve safely | Yes, `Retry-After: 1` |
| 500 | `internal_error` | Unexpected; details are in the logs under `request_id` | Yes, with backoff |

### `GET /health`

```json
{ "status": "ok", "model_version": "1.0.0", "test_accuracy": 0.933 }
```

---

## Project layout

```
.
├── src/
│   ├── config.py        # paths, schema, and every env-tunable knob
│   ├── model.py         # train / save / load the pipeline (+ drift reference stats)
│   ├── validation.py    # hardened input validation + typed error taxonomy
│   ├── drift.py         # out-of-distribution detection against training stats
│   ├── registry.py      # thread-safe model cache, S3 fetch, checksum pinning
│   ├── observability.py # structured JSON logs + CloudWatch EMF metrics
│   ├── inference.py     # transport-agnostic: validate, predict, annotate
│   ├── handler.py       # Lambda entry points (warmup, time budget, routing)
│   ├── api.py           # local FastAPI server (same inference code)
│   └── train.py         # CLI: python -m src.train
├── tests/               # 184 tests incl. industrial edge cases (see docs/)
├── scripts/
│   └── smoke_test.py    # offline end-to-end check, no AWS needed
├── Dockerfile           # container-image Lambda (model baked in)
├── serverless.yml       # deploy option A — Serverless Framework
├── template.yaml        # deploy option B — AWS SAM
├── Makefile             # make install / train / test / serve / smoke / deploy-*
├── requirements.txt     # dev + runtime deps
├── requirements-lambda.txt  # lean runtime-only deps for the image
├── docs/
│   ├── architecture.md          # layered design, request lifecycle, cold starts
│   └── production-hardening.md  # failure modes, guards, and the tests holding them
└── .github/workflows/   # ci.yml (test + build) · deploy.yml (manual AWS deploy)
```

---

## Design decisions & FAQ

**Why bake the model into the image instead of loading from S3?**
Simplicity and cold-start speed for this reference. For frequently-retrained
models, load from S3/a model registry at cold start and cache it in-process
(same `@lru_cache` pattern) so you can ship new models without rebuilding images.

**How do I swap in my own model?**
Replace `build_pipeline()`/`train()` in `src/model.py`, update `FEATURE_NAMES`
and `TARGET_NAMES` in `src/config.py`, and adjust the validation/response shape
in `src/inference.py`. The handler, API, infra, and CI don't change.

**How do I reduce cold starts?**
Increase `memorySize` (more memory = proportionally more CPU, so the model loads
faster), keep the image lean, and — if steady low latency matters — configure
Lambda **provisioned concurrency**.

**Why two IaC tools?** So you can adopt this regardless of house style. They
produce equivalent infrastructure; delete whichever you don't use.

**Is Iris a toy?** Yes, intentionally. The value here is the *deployment
skeleton* — everything from `inference.py` outward is production-shaped and
model-agnostic.

---

## License

[MIT](LICENSE) © 2026 Abhishek Mittal
