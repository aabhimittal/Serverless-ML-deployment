"""Local FastAPI server.

Runs the *exact same* inference code path as the Lambda handler, so you can
develop and test against ``http://localhost:8000`` before ever touching AWS.

    uvicorn src.api:app --reload
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .inference import ValidationError, get_model, predict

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
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    metadata = getattr(model, "metadata_", {})
    return {
        "status": "ok",
        "model_version": metadata.get("model_version", "unknown"),
        "test_accuracy": metadata.get("test_accuracy"),
    }


@app.post("/predict")
def predict_endpoint(request: PredictRequest) -> JSONResponse:
    payload = request.model_dump()
    try:
        result = predict(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse(content=result)
