"""Phase 16/18 Authenticated Purchase-Intention and Early-Stage Prediction Routes."""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from api.core.config import get_settings
from api.core.db import get_db, record_audit_event, utc_now_iso
from api.core.rate_limiter import acquire_heavy_slot, rate_limit_dependency
from api.core.security import CurrentUser, extract_client_ip, get_authenticated_user
from api.schemas.seqvisionx.prediction import (
    EarlyPredictRequest,
    EarlyPredictResponse,
    PredictBatchResponse,
    PredictRequest,
)
from api.services.seqvisionx.dataset_service import DatasetNotFoundError, DatasetValidationError
from api.services.seqvisionx.inference_service import run_batch_prediction, run_early_stage_prediction
from api.services.seqvisionx.model_registry import (
    CheckpointValidationError,
    ModelNotFoundError,
    ModelUnavailableError,
    SchemaIncompatibleError,
)

router = APIRouter(tags=["SeqVisionX v1 Prediction"])

_heavy_rate_guard = rate_limit_dependency(
    "heavy_compute",
    limit_getter=lambda: get_settings().rate_limit_heavy_per_min,
)


def _rid(request: Request) -> str:
    return str(getattr(request.state, "request_id", None) or f"req_{uuid.uuid4().hex[:12]}")


def _log_prediction_metadata(
    *,
    user_id: str,
    dataset_id: str | None,
    model_name: str,
    early_stage: str | None,
    row_count: int,
    summary: dict,
) -> None:
    if not dataset_id:
        return
    try:
        with get_db(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO predictions_meta (
                    prediction_id, user_id, dataset_id, model_name, early_stage, row_count, summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"pred_{uuid.uuid4().hex[:12]}",
                    user_id,
                    dataset_id,
                    model_name,
                    early_stage,
                    int(row_count),
                    json.dumps(summary, default=str),
                    utc_now_iso(),
                ),
            )
    except Exception:
        pass


@router.post("/predict", response_model=PredictBatchResponse, summary="Batch or single-session purchase-intention prediction")
async def predict(
    req: PredictRequest,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> PredictBatchResponse:
    """Run batch-chunked prediction under strict tenant isolation, row bounds, and concurrency limits."""
    cfg = get_settings()
    if req.events and len(req.events) > 500:
        raise HTTPException(status_code=422, detail="Inline event prediction is bounded to 500 events maximum.")
    if req.session_ids and len(req.session_ids) > cfg.max_predict_rows:
        raise HTTPException(status_code=422, detail=f"Batch prediction is bounded to {cfg.max_predict_rows} sessions per request.")

    rid = _rid(request)
    sem = await acquire_heavy_slot()
    try:
        res = run_batch_prediction(
            request_id=rid,
            model_id=req.model_id,
            dataset_id=req.dataset_id,
            session_ids=req.session_ids,
            session_id=req.session_id,
            events=req.events,
            prefix_stage=req.prefix_stage,
            merchant_domain=req.merchant_domain,
            calibration_method=req.calibration_method,
            threshold_policy=req.threshold_policy,
        )
        n_preds = len(res.get("predictions", []))
        _log_prediction_metadata(
            user_id=current_user.id,
            dataset_id=req.dataset_id,
            model_name=str(res.get("model_id", req.model_id or "default")),
            early_stage=str(req.prefix_stage) if req.prefix_stage else None,
            row_count=n_preds,
            summary={"predicted_positive_count": sum(1 for p in res.get("predictions", []) if p.get("predicted_label") == 1)},
        )
        record_audit_event(
            event_type="PREDICT_RUN",
            outcome="success",
            user_id=current_user.id,
            request_id=rid,
            ip_address=extract_client_ip(request),
            resource_type="dataset" if req.dataset_id else "inline_events",
            resource_id=req.dataset_id,
            details={"model_id": res.get("model_id"), "predictions_count": n_preds},
        )
        return PredictBatchResponse(**res)
    except (ModelNotFoundError, DatasetNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (SchemaIncompatibleError, CheckpointValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        sem.release()


@router.post("/predict/early", response_model=EarlyPredictResponse, summary="Multi-stage early prediction at 20%, 40%, 60%, 80%")
async def predict_early(
    req: EarlyPredictRequest,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> EarlyPredictResponse:
    """Evaluate an owned session across 20%, 40%, 60%, and 80% prefix stages under concurrency guards."""
    if req.events and len(req.events) > 500:
        raise HTTPException(status_code=422, detail="Inline early prediction is bounded to 500 events maximum.")

    rid = _rid(request)
    sem = await acquire_heavy_slot()
    try:
        res = run_early_stage_prediction(
            request_id=rid,
            model_id=req.model_id,
            session_id=req.session_id,
            dataset_id=req.dataset_id,
            events=req.events,
            merchant_domain=req.merchant_domain,
            calibration_method=req.calibration_method,
            threshold_policy=req.threshold_policy,
        )
        _log_prediction_metadata(
            user_id=current_user.id,
            dataset_id=req.dataset_id,
            model_name=str(res.get("model_id", req.model_id or "default")),
            early_stage="20_40_60_80",
            row_count=len(res.get("stages", [])),
            summary={"trajectory_summary": res.get("trajectory_summary")},
        )
        record_audit_event(
            event_type="PREDICT_EARLY_RUN",
            outcome="success",
            user_id=current_user.id,
            request_id=rid,
            ip_address=extract_client_ip(request),
            resource_type="dataset" if req.dataset_id else "inline_events",
            resource_id=req.dataset_id,
            details={"model_id": res.get("model_id")},
        )
        return EarlyPredictResponse(**res)
    except (ModelNotFoundError, DatasetNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (SchemaIncompatibleError, CheckpointValidationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (DatasetValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        sem.release()
