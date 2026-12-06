"""Phase 16/18 Authenticated User-Scoped Production Onboarding & Drift Monitoring Routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from api.core.config import get_settings
from api.core.db import record_audit_event
from api.core.rate_limiter import acquire_heavy_slot, rate_limit_dependency
from api.core.security import CurrentUser, extract_client_ip, get_authenticated_user
from api.schemas.seqvisionx.monitoring import MonitoringEvaluateRequest, MonitoringResponse
from api.services.seqvisionx.dataset_service import DatasetNotFoundError, DatasetValidationError
from api.services.seqvisionx.monitoring_service import monitoring_service

router = APIRouter(prefix="/monitoring", tags=["SeqVisionX v1 Monitoring"])

_general_rate_guard = rate_limit_dependency(
    "general",
    limit_getter=lambda: get_settings().rate_limit_general_per_min,
)
_heavy_rate_guard = rate_limit_dependency(
    "heavy_compute",
    limit_getter=lambda: get_settings().rate_limit_heavy_per_min,
)


@router.get("/{merchant_id}", response_model=MonitoringResponse, summary="Get user-scoped merchant drift, schema, and calibration monitoring state")
def get_monitoring(
    merchant_id: str,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> MonitoringResponse:
    """Return latest HEALTHY/WARNING/CRITICAL drift status scoped strictly to current_user."""
    rid = str(getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}")
    return MonitoringResponse(
        **monitoring_service.get_merchant_status(
            request_id=rid,
            merchant_id=merchant_id,
            owner_user_id=current_user.id,
        )
    )


@router.post("/{merchant_id}/evaluate", response_model=MonitoringResponse, summary="Evaluate owned prepared merchant batch for drift and schema shifts")
async def evaluate_monitoring_batch(
    merchant_id: str,
    req: MonitoringEvaluateRequest,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> MonitoringResponse:
    rid = str(getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}")
    sem = await acquire_heavy_slot()
    try:
        res = monitoring_service.evaluate_dataset_batch(
            request_id=rid,
            merchant_id=merchant_id,
            dataset_id=req.dataset_id,
            model_id=req.model_id,
            catalogue_present=req.catalogue_present,
            include_labels_if_available=req.include_labels_if_available,
            owner_user_id=current_user.id,
        )
        record_audit_event(
            event_type="MONITORING_EVALUATE",
            outcome="success",
            user_id=current_user.id,
            request_id=rid,
            ip_address=extract_client_ip(request),
            resource_type="dataset",
            resource_id=req.dataset_id,
            details={"merchant_id": merchant_id, "status": res.get("status")},
        )
        return MonitoringResponse(**res)
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        sem.release()
