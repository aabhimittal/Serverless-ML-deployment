# Architecture

This document explains *how the pieces fit together* and the reasoning behind the
structure. For the hands-on walkthrough, see the [README](../README.md).

## Layered design

The code is split into layers with a strict dependency direction. Each layer
depends only on the ones below it, which is what makes the inference logic
reusable across Lambda and a local server, and easy to test in isolation.

```
  ┌─────────────────────────────────────────────────────────────┐
  │  Transport            handler.py (Lambda)   api.py (FastAPI)  │   knows about HTTP/AWS
  ├─────────────────────────────────────────────────────────────┤
  │  Inference            inference.py                            │   validate + predict (pure)
  ├─────────────────────────────────────────────────────────────┤
  │  Model                model.py                                │   train / save / load
  ├─────────────────────────────────────────────────────────────┤
  │  Config               config.py                              │   paths + schema
  └─────────────────────────────────────────────────────────────┘
```

- **`config.py`** — the single source of truth for the model path and the
  feature/label schema. Everything else imports from here, so there's exactly one
  place to change when the schema changes.
- **`model.py`** — everything about the model *as an artifact*: how it's built,
  trained, serialised, and loaded. No knowledge of serving.
- **`inference.py`** — turns a raw request payload into a response dict. Pure
  Python in/out, no framework imports. This is the reusability seam: because it
  depends on nothing above it, both transports call it unchanged.
- **`handler.py` / `api.py`** — the two transports. They are thin: parse input,
  call `inference.predict()`, format output/errors. The Lambda handler is the
  only place that understands API Gateway event shapes.

## Request lifecycle (deployed)

```
1. Client sends  POST /predict  with a JSON body.
2. API Gateway (HTTP API) receives it and invokes the predict Lambda with a
   proxy-integration event: { "body": "<json string>", "requestContext": {...} }.
3. Lambda cold start (first request only):
     - the container starts,
     - the Python process imports src.handler,
     - inference.get_model() deserialises model.joblib (baked into the image),
     - the model is cached in memory (@lru_cache).
   Warm requests skip all of this.
4. predict_handler parses the body, inference.predict() validates + scores it.
5. The handler returns { statusCode, headers, body } and API Gateway relays the
   JSON to the client.
```

The **cold vs warm** distinction is the defining performance characteristic of
serverless ML. The design pushes every expensive one-time cost (model load) into
the cold path and keeps the warm path to just `model.predict()`.

## Why a container image

scikit-learn pulls in scipy and numpy; together they exceed Lambda's 250 MB
unzipped limit for zip-based deployments. Container images support up to 10 GB and
let us use AWS's maintained Python base image. The image is self-contained (model
baked in), so a cold start has no network dependency.

## Cold-start mitigations in this repo

| Lever | Where |
|---|---|
| Model cached per-process | `inference.get_model()` `@lru_cache` |
| Model baked into image (no S3 fetch) | `Dockerfile` (`python -m src.train`) |
| Lean runtime deps | `requirements-lambda.txt` |
| Extra CPU via memory | `memorySize` in `serverless.yml` / `template.yaml` |

For latency-critical workloads, add **provisioned concurrency** so a pool of warm
containers is always ready.

## Extending to a real model

1. Swap the estimator/training in `model.py`.
2. Update `FEATURE_NAMES` / `TARGET_NAMES` in `config.py` and the response shape
   in `inference.py`.
3. If the model is large or retrained often, load it from S3/a registry at cold
   start (keep the `@lru_cache`) instead of baking it into the image, so new
   models ship without an image rebuild.

Everything from the transport layer outward — handler, API, IaC, CI — is
model-agnostic and stays unchanged.

## Security & operations notes

- **Auth:** the sample HTTP API is public. Add an API Gateway authorizer, API
  keys, or IAM auth before exposing a real endpoint.
- **Input limits:** validation rejects malformed input early; also cap batch size
  and request size at the gateway to bound per-invocation cost.
- **Observability:** Lambda logs to CloudWatch automatically. `model_version` is
  echoed in every response and `/health` so you can attribute predictions to a
  specific model build.
- **Cost:** you pay per request and per GB-second. `/health` polling and large
  batch requests both cost money — size `memorySize` against the latency you need.
```
