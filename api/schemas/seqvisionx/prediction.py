"""Purchase-intention and early-prefix prediction schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EventInput(BaseModel):
    event_time: str = Field(..., description="Timestamp ISO/UTC string, e.g. '2019-11-05 10:15:00 UTC'")
    event_type: Literal["view", "cart"] = Field(..., description="Observed pre-purchase event type (view or cart)")
    product_id: int = Field(..., gt=0)
    category_id: int | None = Field(default=None, ge=0)
    category_code: str | None = Field(default=None)
    brand: str | None = Field(default=None)
    price: float | None = Field(default=None, ge=0.0)


class PredictRequest(BaseModel):
    dataset_id: str | None = Field(default=None, min_length=3, max_length=80)
    session_ids: list[str] | None = Field(default=None, max_length=2000)
    session_id: str | None = Field(default=None, max_length=128)
    events: list[EventInput] | None = Field(default=None, min_length=1, max_length=300)
    prefix_stage: Literal[20, 40, 60, 80] | None = Field(default=None)
    model_id: str = Field(default="di_stack_oof_lr_83")
    merchant_domain: str | None = Field(default=None, max_length=64)
    calibration_method: Literal["uncalibrated", "platt", "isotonic", "prior_odds"] = Field(default="platt")
    threshold_policy: Literal["val_f1_opt", "val_acc_opt"] = Field(default="val_f1_opt")


class PredictResponse(BaseModel):
    prediction_id: str
    request_id: str
    session_id: str
    predicted_purchase_probability: float
    uncalibrated_probability: float
    predicted_class: int
    decision_threshold: float
    threshold_policy: str
    prefix_stage: int | None
    model_id: str
    model_version: str
    feature_schema_version: str
    calibration_method: str
    calibration_metadata: dict[str, Any]
    timestamp: str
    prediction_status: Literal["completed"]


class PredictBatchResponse(BaseModel):
    request_id: str
    model_id: str
    model_version: str
    feature_schema_version: str
    calibration_method: str
    decision_threshold: float
    threshold_policy: str
    n_predictions: int
    latency_ms: float
    memory_rss_mb: float
    predictions: list[PredictResponse]


class EarlyPredictRequest(BaseModel):
    dataset_id: str | None = Field(default=None, min_length=3, max_length=80)
    session_id: str = Field(default="session_example", min_length=1, max_length=128)
    events: list[EventInput] | None = Field(default=None, min_length=1, max_length=300)
    model_id: str = Field(default="di_stack_oof_lr_83")
    merchant_domain: str | None = Field(default=None, max_length=64)
    calibration_method: Literal["uncalibrated", "platt", "isotonic", "prior_odds"] = Field(default="platt")
    threshold_policy: Literal["val_f1_opt", "val_acc_opt"] = Field(default="val_f1_opt")


class EarlyStagePredictionItem(BaseModel):
    stage: Literal[20, 40, 60, 80]
    prefix_length: int
    probability: float
    uncalibrated_probability: float
    predicted_class: int


class EarlyPredictResponse(BaseModel):
    request_id: str
    session_id: str
    model_id: str
    model_version: str
    feature_schema_version: str
    calibration_method: str
    decision_threshold: float
    predictions: list[EarlyStagePredictionItem]
    monotonicity_enforced: bool = False
    interpretation_note: str
    latency_ms: float
