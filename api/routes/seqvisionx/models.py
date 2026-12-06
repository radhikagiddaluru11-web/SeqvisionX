"""Phase 16/18 Authenticated Model Registry Listing & Controlled Model Comparison Routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from api.core.config import get_settings
from api.core.db import record_audit_event
from api.core.rate_limiter import acquire_heavy_slot, rate_limit_dependency
from api.core.security import CurrentUser, extract_client_ip, get_authenticated_user
from api.schemas.seqvisionx.model import (
    CompareModelsRequest,
    CompareModelsResponse,
    ModelListResponse,
    ModelMetadataOut,
)
from api.services.seqvisionx.dataset_service import DatasetNotFoundError, DatasetValidationError
from api.services.seqvisionx.inference_service import run_model_comparison
from api.services.seqvisionx.model_registry import phase16_registry

router = APIRouter(prefix="/models", tags=["SeqVisionX v1 Models & Comparison"])

_general_rate_guard = rate_limit_dependency(
    "general",
    limit_getter=lambda: get_settings().rate_limit_general_per_min,
)
_heavy_rate_guard = rate_limit_dependency(
    "heavy_compute",
    limit_getter=lambda: get_settings().rate_limit_heavy_per_min,
)


@router.get("", response_model=ModelListResponse, summary="List registered models and compatibility metadata")
def list_models(
    schema_family: str | None = None,
    merchant_domain: str | None = None,
    _current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> ModelListResponse:
    """Return full model registry inventory including Phase 10, Phase 13, and Phase 15 model families."""
    specs = phase16_registry.list_models()
    default_id, policy = phase16_registry.get_default_model_id(schema_family=schema_family, merchant_domain=merchant_domain)
    out = []
    for s in specs:
        out.append(
            ModelMetadataOut(
                model_id=s.model_id,
                model_version=s.model_version,
                model_family=s.model_family,
                dataset_domain=s.dataset_domain,
                feature_schema_version=s.feature_schema_version,
                n_required_features=len(s.required_features),
                required_features_preview=s.required_features[:12],
                optional_features=s.optional_features[:12],
                checkpoint_location=s.checkpoint_location,
                checkpoint_exists=(s.model_status == "available"),
                preprocessing_config=s.preprocessing_config,
                calibration_config=s.calibration_config,
                supported_prefix_stages=s.supported_prefix_stages,
                explainability_support=s.explainability_support,
                validation_thresholds=s.validation_thresholds,
                validation_evidence=s.validation_evidence,
                recommended_default_for=s.recommended_default_for,
                model_status=s.model_status,  # type: ignore[arg-type]
                loaded_in_memory=(s.model_id in phase16_registry._loaded_bundles),
            )
        )
    avail_cnt = sum(1 for s in specs if s.model_status == "available")
    return ModelListResponse(
        default_model_id=default_id,
        default_selection_policy=policy,
        total_models=len(out),
        available_models=avail_cnt,
        models=out,
    )


@router.post("/compare", response_model=CompareModelsResponse, summary="Compare compatible models on the same dataset and prefixes")
async def compare_models(
    req: CompareModelsRequest,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> CompareModelsResponse:
    """Run controlled side-by-side comparison for an owned dataset under concurrency guards."""
    cfg = get_settings()
    if req.session_ids and len(req.session_ids) > cfg.max_predict_rows:
        raise HTTPException(status_code=422, detail=f"Comparison is bounded to {cfg.max_predict_rows} sessions.")

    rid = str(getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}")
    sem = await acquire_heavy_slot()
    try:
        res = run_model_comparison(
            request_id=rid,
            dataset_id=req.dataset_id,
            model_ids=req.model_ids,
            session_ids=req.session_ids,
            prefix_stage=req.prefix_stage,
            calibration_method=req.calibration_method,
            threshold_policy=req.threshold_policy,
            dataset_split_role=req.dataset_split_role,
        )
        record_audit_event(
            event_type="MODEL_COMPARE_RUN",
            outcome="success",
            user_id=current_user.id,
            request_id=rid,
            ip_address=extract_client_ip(request),
            resource_type="dataset",
            resource_id=req.dataset_id,
            details={"model_count": len(res.get("results", []))},
        )
        return CompareModelsResponse(**res)
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        sem.release()
