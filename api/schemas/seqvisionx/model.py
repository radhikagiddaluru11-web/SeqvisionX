"""Model registry and model comparison schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ModelMetadataOut(BaseModel):
    model_id: str
    model_version: str
    model_family: str
    dataset_domain: str
    feature_schema_version: str
    n_required_features: int
    required_features_preview: list[str]
    optional_features: list[str]
    checkpoint_location: str
    checkpoint_exists: bool
    preprocessing_config: dict[str, Any]
    calibration_config: dict[str, Any]
    supported_prefix_stages: list[int]
    explainability_support: dict[str, Any]
    validation_thresholds: dict[str, float]
    validation_evidence: dict[str, Any]
    recommended_default_for: list[str]
    model_status: Literal["available", "unavailable_checkpoint_not_persisted", "invalid_checkpoint"]
    loaded_in_memory: bool = False


class ModelListResponse(BaseModel):
    api_version: str = "v1"
    default_model_id: str
    default_selection_policy: str
    total_models: int
    available_models: int
    models: list[ModelMetadataOut]


class CompareModelsRequest(BaseModel):
    dataset_id: str = Field(..., min_length=3, max_length=80)
    model_ids: list[str] = Field(..., min_length=1, max_length=10)
    session_ids: list[str] | None = Field(default=None, max_length=2000)
    prefix_stage: Literal[20, 40, 60, 80] | None = Field(default=None)
    calibration_method: Literal["uncalibrated", "platt", "isotonic", "prior_odds"] = Field(default="platt")
    threshold_policy: Literal["val_f1_opt", "val_acc_opt"] = Field(default="val_f1_opt")
    dataset_split_role: Literal["validation", "test", "unlabeled_inference"] = Field(default="unlabeled_inference")


class ModelComparisonEntry(BaseModel):
    model_id: str
    model_version: str
    model_family: str
    compatible: bool
    incompatibility_reason: str | None = None
    n_evaluated: int = 0
    calibration_method: str | None = None
    decision_threshold: float | None = None
    mean_predicted_probability: float | None = None
    predicted_positive_rate: float | None = None
    latency_ms: float | None = None
    labeled_metrics: dict[str, float] | None = None


class CompareModelsResponse(BaseModel):
    request_id: str
    dataset_id: str
    dataset_split_role: Literal["validation", "test", "unlabeled_inference"]
    ground_truth_labels_available: bool
    prefix_stage: int | None
    n_sessions_requested: int
    comparisons: list[ModelComparisonEntry]
    pairwise_agreement: dict[str, float] | None = None
    evaluation_note: str
