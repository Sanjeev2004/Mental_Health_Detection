"""FastAPI wrapper around the shared classifier.

Run from the repository root::

    uvicorn app.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from mental_health.inference import ModelNotAvailableError, predict as predict_text

app = FastAPI(
    title="Mental Health Detection API",
    description=(
        "Educational 3-class text classifier (normal, stress/anxiety, depressed). "
        "It does not diagnose and it does not detect a crisis as its own class. "
        "Suicidal statements in the training data were labeled depressed."
    ),
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


class PredictResponse(BaseModel):
    label: str
    label_id: str
    confidence: float
    probabilities: dict[str, float]
    model: str
    cleaned_text: str


@app.get("/")
def health():
    return {
        "message": "Mental Health Detection API",
        "endpoint": "/predict",
        "disclaimer": (
            "Educational classifier only. Not a medical diagnosis. "
            "If you need help now, contact local emergency services. "
            "In the United States, call or text 988."
        ),
    }


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(body: PredictRequest):
    try:
        return predict_text(body.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
