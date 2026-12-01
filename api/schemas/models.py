"""Pydantic v2 schemas for dataset upload, preprocessing, prediction, and XAI."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ClickEventIn(BaseModel):
    event_time: str = Field(..., description="Timestamp ISO/UTC string, e.g. '2019-11-05 10:15:00 UTC'")
    event_type: Literal["view", "cart"] = Field(..., description="Observed pre-purchase event type (view or cart)")
    product_id: int = Field(..., gt=0)
    category_id: int = Field(default=1, gt=0)
    category_code: str = Field(default="unknown")
    brand: str = Field(default="unknown")
    price: float = Field(..., ge=0.0)


class PredictRequest(BaseModel):
    session_id: str = Field(default="custom_session_1")
    model_name: Literal["easp_net", "lightgbm", "xgboost", "seqdt", "gru", "lstm", "transformer", "logistic_regression", "decision_tree", "random_forest"] = "easp_net"
    events: list[ClickEventIn] = Field(..., min_length=1, max_length=200)
    completion_stage_label: str = Field(default="observed_prefix")


class PredictResponse(BaseModel):
    session_id: str
    model_used: str
    predicted_probability: float
    decision_threshold: float
    prediction_label: int
    prediction_category: str
    prediction_confidence: str
    prefix_length: int
    completion_stage_label: str
    prediction_timestamp: str
    prediction_horizon_seconds: int = 86400
    explanation_reference_id: str
    data_mode: str = "real_model_inference"


class ExplainRequest(BaseModel):
    session_id: str = Field(default="custom_session_1")
    model_name: Literal["easp_net", "lightgbm", "xgboost", "seqdt"] = "easp_net"
    events: list[ClickEventIn] = Field(..., min_length=1, max_length=200)
    include_counterfactual: bool = True


class FeatureContribution(BaseModel):
    feature: str
    value: float
    contribution: float


class EventContribution(BaseModel):
    step: int
    event_type: str
    price: float
    inter_event_sec: float
    attention_weight: float | None = None
    perturbation_delta_prob: float | None = None


class ExplainResponse(BaseModel):
    session_id: str
    model_used: str
    predicted_probability: float
    decision_threshold: float
    prediction_category: str
    prediction_confidence: str
    top_influential_features: list[FeatureContribution]
    positive_contributions: list[FeatureContribution]
    negative_contributions: list[FeatureContribution]
    event_contributions: list[EventContribution]
    adaptive_gate_weights: dict[str, float] | None = None
    tree_decision_path: list[dict[str, Any]] | None = None
    counterfactual: dict[str, Any] | None = None
    limitations: str
    data_mode: str = "real_model_inference"


class PreprocessRequest(BaseModel):
    dataset_id: str | None = Field(default=None, description="Uploaded dataset ID from /api/upload-dataset")
    inactivity_timeout_seconds: int = Field(default=1800, ge=60, le=7200)
