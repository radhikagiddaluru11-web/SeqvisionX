"""Phase 16/18 Authenticated Semantic Schema Detection and Bounded Feature Preparation Routes."""

from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException, Request

from api.core.config import get_settings
from api.core.db import record_audit_event
from api.core.rate_limiter import acquire_heavy_slot, rate_limit_dependency
from api.core.security import CurrentUser, extract_client_ip, get_authenticated_user
from api.schemas.seqvisionx.dataset import (
    PrepareDatasetRequest,
    PrepareDatasetResponse,
    SchemaDetectionRequest,
    SchemaDetectionResponse,
)
from api.services.seqvisionx.dataset_service import DatasetNotFoundError, DatasetValidationError
from api.services.seqvisionx.feature_service import prepare_dataset_features
from api.services.seqvisionx.schema_service import detect_dataset_schema

router = APIRouter(prefix="/datasets", tags=["SeqVisionX v1 Schemas & Preparation"])

_heavy_rate_guard = rate_limit_dependency(
    "heavy_compute",
    limit_getter=lambda: get_settings().rate_limit_heavy_per_min,
)


@router.post("/{dataset_id}/detect-schema", response_model=SchemaDetectionResponse, summary="Detect schema compatibility and semantic bounds")
def detect_schema(
    dataset_id: str,
    req: SchemaDetectionRequest = Body(default=SchemaDetectionRequest()),
    _current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> SchemaDetectionResponse:
    """Detect schema compatibility for an owned dataset without leaking cross-tenant metadata."""
    try:
        res = detect_dataset_schema(
            dataset_id=dataset_id,
            target_merchant_domain=req.target_merchant_domain,
            validate_semantic_units=req.validate_semantic_units,
        )
        return SchemaDetectionResponse(**res)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Schema detection failed: {exc}") from exc


@router.post("/{dataset_id}/prepare", response_model=PrepareDatasetResponse, summary="Extract causal behavioural prefix features (20/40/60/80%)")
async def prepare_dataset(
    dataset_id: str,
    request: Request,
    req: PrepareDatasetRequest = Body(default=PrepareDatasetRequest()),
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> PrepareDatasetResponse:
    """Chronologically reconstruct sessions/prefixes under concurrency limits and persist Parquet outputs."""
    cfg = get_settings()
    bounded_sessions = req.max_sessions
    if bounded_sessions is None or bounded_sessions > cfg.max_predict_rows:
        bounded_sessions = cfg.max_predict_rows

    sem = await acquire_heavy_slot()
    try:
        res = prepare_dataset_features(
            dataset_id=dataset_id,
            inactivity_timeout_seconds=req.inactivity_timeout_seconds,
            prefix_stages=list(req.prefix_stages),
            include_catalogue_features=req.include_catalogue_features,
            max_sessions=bounded_sessions,
        )
        record_audit_event(
            event_type="DATASET_PREPARE",
            outcome="success",
            user_id=current_user.id,
            request_id=getattr(request.state, "request_id", None),
            ip_address=extract_client_ip(request),
            resource_type="dataset",
            resource_id=dataset_id,
            details={"sessions_processed": res.get("sessions_processed")},
        )
        return PrepareDatasetResponse(**res)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Feature preparation failed: {exc}") from exc
    finally:
        sem.release()
