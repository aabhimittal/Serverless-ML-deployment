"""Local FastAPI server.

Runs the *exact same* inference code path as the Lambda handler, so you can
develop and test against ``http://localhost:8000`` before ever touching AWS.

    uvicorn src.api:app --reload

Pydantic handles the outer request shape (so you get OpenAPI docs for free), but
the authoritative validation is still :mod:`src.validation` — the same rules the
Lambda enforces. Anything Pydantic lets through is checked again there, so local
and deployed behaviour cannot diverge.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .inference import InferenceError, get_model, predict
from .registry import model_metadata

app = FastAPI(
    title="Serverless ML Deployment — Iris Classifier",
    description="Same inference code that runs on AWS Lambda, served locally.",
    version="1.0.0",
)


class Instance(BaseModel):
    """A single Iris measurement (all values in centimetres)."""

    sepal_length: float = Field(..., examples=[5.1])
    sepal_width: float = Field(..., examples=[3.5])
    petal_length: float = Field(..., examples=[1.4])
    petal_width: float = Field(..., examples=[0.2])


class PredictRequest(BaseModel):
    instances: list[Instance]


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        model = get_model()
        model.predict([[5.1, 3.5, 1.4, 0.2]])
    except Exception as exc:  # noqa: BLE001 - report unhealthy, never raise
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metadata = model_metadata()
    return {
        "status": "ok",
        "model_version": metadata.get("model_version", "unknown"),
        "test_accuracy": metadata.get("test_accuracy"),
        "trained_with_sklearn": metadata.get("trained_with_sklearn"),
    }


@app.post("/predict")
async def predict_endpoint(request: Request) -> JSONResponse:
    """Score a batch of instances.

    Reads the raw body rather than a Pydantic model so that the service-level
    validation rules (NaN rejection, boolean rejection, batch limits) apply
    identically here and on Lambda. ``PredictRequest`` above still documents the
    schema in the OpenAPI spec.
    """
    try:
        payload = await request.json()
    except Exception as exc:  # noqa: BLE001 - malformed JSON
        raise HTTPException(status_code=400, detail=f"Body is not valid JSON: {exc}") from exc

    try:
        result = predict(payload)
    except InferenceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(content=result)
