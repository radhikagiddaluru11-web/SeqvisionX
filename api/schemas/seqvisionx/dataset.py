"""Dataset upload, profiling, schema detection, and preparation schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


SchemaFamily = Literal[
    "REES46_125",
    "RETAILROCKET_101",
    "CANONICAL_83",
    "CLOCK_FREE_78",
    "PARTIAL_BEHAVIOURAL",
    "UNSUPPORTED",
]

CompatibilityVerdict = Literal["FULLY_COMPATIBLE", "PARTIALLY_COMPATIBLE", "INCOMPATIBLE"]


class DatasetUploadResponse(BaseModel):
    dataset_id: str
    filename: str
    file_format: Literal["csv", "parquet"]
    file_size_bytes: int
    row_count: int
    column_count: int
    columns: list[str]
    missing_core_columns: list[str]
    duplicate_upload_detected: bool = False
    sha256_prefix: str
    upload_status: Literal["uploaded", "duplicate_reused"]
    created_at_utc: str


class DatasetInfoResponse(BaseModel):
    dataset_id: str
    filename: str
    file_format: Literal["csv", "parquet"]
    file_size_bytes: int
    row_count: int
    column_count: int
    columns: list[str]
    upload_status: str
    prepared: bool
    prepared_rows: int | None = None
    detected_schema_family: str | None = None
    created_at_utc: str


class DatasetStatusResponse(BaseModel):
    dataset_id: str
    status: Literal["uploaded", "profiled", "schema_detected", "prepared"]
    prepared: bool
    detected_schema_family: str | None = None
    recommended_model_id: str | None = None
    updated_at_utc: str


class DatasetDeleteResponse(BaseModel):
    dataset_id: str
    deleted: bool
    removed_artifacts_count: int
    message: str


class DatasetProfileResponse(BaseModel):
    dataset_id: str
    row_count: int
    column_count: int
    unique_customers: int | None = None
    unique_sessions: int | None = None
    unique_products: int | None = None
    event_distribution: dict[str, int] | None = None
    timestamp_coverage: dict[str, str | int | None] | None = None
    missing_value_percentages: dict[str, float]
    duplicate_rows: int
    purchase_event_available: bool | None = None
    session_statistics: dict[str, float | int | None] | None = None
    data_quality_warnings: list[str]


class SchemaDetectionRequest(BaseModel):
    target_merchant_domain: str | None = Field(
        default=None,
        description="Optional merchant hint ('rees46', 'retailrocket', or custom identifier).",
    )
    validate_semantic_units: bool = Field(
        default=True,
        description="Run semantic unit and range validation (beyond column names alone).",
    )


class SchemaDetectionResponse(BaseModel):
    dataset_id: str
    detected_structure: Literal["raw_event_log", "engineered_feature_table", "unsupported"]
    detected_schema_family: SchemaFamily
    supported_schemas: list[SchemaFamily]
    compatible_features: list[str]
    missing_features: dict[str, list[str]]
    extra_features: list[str]
    semantic_incompatibilities: list[str]
    catalogue_availability: dict[str, Any]
    required_transformations: list[str]
    recommended_model_family: str
    recommended_model_id: str
    recommendation_rationale: str
    compatibility_verdict: CompatibilityVerdict


class PrepareDatasetRequest(BaseModel):
    merchant_domain: str | None = Field(default=None, description="Optional merchant identifier for metadata tagging.")
    inactivity_timeout_seconds: int = Field(default=1800, ge=60, le=14400)
    prefix_stages: list[Literal[20, 40, 60, 80]] = Field(default=[20, 40, 60, 80])
    include_catalogue_features: bool = Field(default=True)
    max_sessions: int = Field(default=10000, ge=1, le=200000)


class PrepareDatasetResponse(BaseModel):
    dataset_id: str
    status: Literal["prepared"]
    input_structure: Literal["raw_event_log", "engineered_feature_table"]
    sessions_processed: int
    prefix_rows_generated: int
    prefix_stages_generated: list[int]
    feature_schema_version: str
    canonical_83_complete: bool
    rees46_125_complete: bool
    retailrocket_101_complete: bool
    catalogue_availability: dict[str, bool]
    leakage_prevention_verified: bool
    fabricated_features_count: int = 0
    prepared_parquet_available: bool
    processing_seconds: float
