"""Drift and onboarding monitoring schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class MonitoringAlertItem(BaseModel):
    level: Literal["WARNING", "CRITICAL"]
    code: str
    detail: str


class MonitoringEvaluateRequest(BaseModel):
    dataset_id: str = Field(..., min_length=3, max_length=80)
    model_id: str = Field(default="joint_stack_oof_lr_83")
    catalogue_present: bool = Field(default=False)
    include_labels_if_available: bool = Field(default=True)


class MonitoringResponse(BaseModel):
    request_id: str
    merchant_id: str
    model_id: str
    model_version: str
    status: Literal["HEALTHY", "WARNING", "CRITICAL"]
    schema_compatible: bool
    feature_missingness: dict[str, Any]
    feature_psi: dict[str, Any]
    prediction_psi: float | None
    calibration_status: dict[str, Any]
    prediction_distribution: dict[str, float | int | None] | None = None
    last_monitoring_timestamp: str
    alerts: list[MonitoringAlertItem]
    governance_action: str
    automatic_retraining_on_drift_allowed: bool = False
