"""Explainable AI request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from api.schemas.seqvisionx.prediction import EventInput


class ExplainRequest(BaseModel):
    dataset_id: str | None = Field(default=None, min_length=3, max_length=80)
    session_id: str | None = Field(default=None, max_length=128)
    events: list[EventInput] | None = Field(default=None, min_length=1, max_length=250)
    prefix_stage: Literal[20, 40, 60, 80] | None = Field(default=None)
    model_id: str = Field(default="di_stack_oof_lr_83")
    merchant_domain: str | None = Field(default=None, max_length=64)
    calibration_method: Literal["uncalibrated", "platt", "isotonic", "prior_odds"] = Field(default="platt")
    top_k: int = Field(default=6, ge=1, le=20)
    ig_steps: int = Field(default=20, ge=8, le=64)


class FeatureAttributionItem(BaseModel):
    feature: str
    value: float
    attribution: float


class EventAttributionItem(BaseModel):
    step: int
    event_type: str
    attribution_score: float
    attention_weight: float | None = None


class ExplainResponse(BaseModel):
    request_id: str
    session_id: str
    model_id: str
    model_version: str
    feature_schema_version: str
    prefix_stage: int | None
    prediction_probability: float
    uncalibrated_probability: float
    decision_threshold: float
    top_positive_contributions: list[FeatureAttributionItem]
    top_negative_contributions: list[FeatureAttributionItem]
    event_level_attributions: list[EventAttributionItem] | None = None
    global_feature_importance: list[FeatureAttributionItem]
    local_vs_global_distinction: str
    prefix_stage_explanation: str
    explanation_method: str
    baseline_configuration: dict[str, Any]
    completeness_error: float | None = None
    explanation_warnings: list[str]
    non_causal_disclaimer: str
