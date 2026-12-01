"""Prediction and Explainable AI routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.schemas.models import ExplainRequest, ExplainResponse, PredictRequest, PredictResponse
from api.services.inference_service import run_explanation, run_prediction
from api.services.model_registry import registry


router = APIRouter(tags=["Inference & XAI"])


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        return run_prediction(req, registry)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@router.post("/explain", response_model=ExplainResponse)
def explain(req: ExplainRequest) -> ExplainResponse:
    try:
        return run_explanation(req, registry)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Explanation failed: {exc}") from exc
