"""Phase 16/18 Authenticated Explainable AI Route."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from api.core.config import get_settings
from api.core.db import record_audit_event
from api.core.rate_limiter import acquire_heavy_slot, rate_limit_dependency
from api.core.security import CurrentUser, extract_client_ip, get_authenticated_user
from api.schemas.seqvisionx.explanation import ExplainRequest, ExplainResponse
from api.services.seqvisionx.dataset_service import DatasetNotFoundError, DatasetValidationError
from api.services.seqvisionx.explanation_service import ExplainabilityUnsupportedError, run_local_explanation
from api.services.seqvisionx.model_registry import (
    CheckpointValidationError,
    ModelNotFoundError,
    ModelUnavailableError,
    SchemaIncompatibleError,
)

router = APIRouter(tags=["SeqVisionX v1 Explainability"])

_heavy_rate_guard = rate_limit_dependency(
    "heavy_compute",
    limit_getter=lambda: get_settings().rate_limit_heavy_per_min,
)


@router.post("/explain", response_model=ExplainResponse, summary="Local & global SHAP / Integrated Gradients explanation")
async def explain(
    req: ExplainRequest,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> ExplainResponse:
    """Compute bounded local TreeSHAP / Gauss-Legendre IG attributions for an authenticated caller."""
    cfg = get_settings()
    if req.events and len(req.events) > 500:
        raise HTTPException(status_code=422, detail="Inline explanation is bounded to 500 events maximum.")
    if req.top_k > cfg.max_explain_rows:
        raise HTTPException(status_code=422, detail=f"top_k cannot exceed {cfg.max_explain_rows}.")
    if req.ig_steps > 128:
        raise HTTPException(status_code=422, detail="ig_steps cannot exceed 128.")

    rid = str(getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}")
    sem = await acquire_heavy_slot()
    try:
        res = run_local_explanation(
            request_id=rid,
            model_id=req.model_id,
            dataset_id=req.dataset_id,
            session_id=req.session_id,
            events=req.events,
            prefix_stage=req.prefix_stage,
            merchant_domain=req.merchant_domain,
            calibration_method=req.calibration_method,
            top_k=req.top_k,
            ig_steps=req.ig_steps,
        )
        record_audit_event(
            event_type="EXPLAIN_RUN",
            outcome="success",
            user_id=current_user.id,
            request_id=rid,
            ip_address=extract_client_ip(request),
            resource_type="dataset" if req.dataset_id else "inline_events",
            resource_id=req.dataset_id,
            details={"model_id": res.get("model_id"), "method": res.get("method")},
        )
        return ExplainResponse(**res)
    except (ModelNotFoundError, DatasetNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (SchemaIncompatibleError, CheckpointValidationError, ExplainabilityUnsupportedError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        sem.release()
