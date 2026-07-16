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
  - [Step 6 — Package as a container image](#step-6--package-as-a-container-image)
  - [Step 7 — Deploy to AWS](#step-7--deploy-to-aws)
  - [Step 8 — Call the live endpoint](#step-8--call-the-live-endpoint)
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
| Tests | pytest | Model, inference, handler, and API layers all covered |
| CI/CD | GitHub Actions | Lint → train → test → build on every push |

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

Four layers are covered independently:

| File | Covers |
|---|---|
| `tests/test_model.py` | training accuracy, save/load round-trip, missing-artifact error |
| `tests/test_inference.py` | validation rules, batch vs single, probability outputs, caching |
| `tests/test_handler.py` | API Gateway event parsing, status codes, error mapping |
| `tests/test_api.py` | the FastAPI endpoints (skipped if FastAPI isn't installed) |

`tests/conftest.py` trains a fresh throwaway model into a temp dir and points the
stack at it via `MODEL_PATH`, so tests never depend on a committed artifact.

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
      "probabilities": { "setosa": 0.9808, "versicolor": 0.0192, "virginica": 0.0 }
    }
  ],
  "model_version": "1.0.0"
}
```

Errors: `400` (bad/missing/non-numeric features or invalid JSON), `503` (model
artifact missing), `500` (anything unexpected — never a silent failure).

### `GET /health`

```json
{ "status": "ok", "model_version": "1.0.0", "test_accuracy": 0.933 }
```

---

## Project layout

```
.
├── src/
│   ├── config.py        # paths, feature/label schema (single source of truth)
│   ├── model.py         # train / save / load the scikit-learn pipeline
│   ├── inference.py     # transport-agnostic: cache model, validate, predict
│   ├── handler.py       # AWS Lambda entry points (predict / health / router)
│   ├── api.py           # local FastAPI server (same inference code)
│   └── train.py         # CLI: python -m src.train
├── tests/               # pytest suite (model / inference / handler / api)
├── scripts/
│   └── smoke_test.py    # offline end-to-end check, no AWS needed
├── Dockerfile           # container-image Lambda (model baked in)
├── serverless.yml       # deploy option A — Serverless Framework
├── template.yaml        # deploy option B — AWS SAM
├── Makefile             # make install / train / test / serve / smoke / deploy-*
├── requirements.txt     # dev + runtime deps
├── requirements-lambda.txt  # lean runtime-only deps for the image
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
