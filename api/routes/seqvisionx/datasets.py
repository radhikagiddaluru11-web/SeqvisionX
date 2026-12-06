"""Phase 16/18 Authenticated Multi-User Dataset Upload, Listing, Status, Inspection, and Deletion Routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile

from api.core.config import get_settings
from api.core.db import record_audit_event
from api.core.rate_limiter import rate_limit_dependency
from api.core.security import CurrentUser, extract_client_ip, get_authenticated_user
from api.schemas.seqvisionx.dataset import (
    DatasetDeleteResponse,
    DatasetInfoResponse,
    DatasetStatusResponse,
    DatasetUploadResponse,
)
from api.services.seqvisionx.dataset_service import (
    DatasetNotFoundError,
    DatasetValidationError,
    delete_dataset,
    get_dataset_preview,
    get_prepared_sessions,
    list_user_datasets,
    load_dataset_meta,
    save_uploaded_dataset,
)

router = APIRouter(prefix="/datasets", tags=["SeqVisionX v1 Datasets"])

_upload_rate_guard = rate_limit_dependency(
    "dataset_upload",
    limit_getter=lambda: get_settings().rate_limit_upload_per_min,
)
_general_rate_guard = rate_limit_dependency(
    "general",
    limit_getter=lambda: get_settings().rate_limit_general_per_min,
)


@router.get("", summary="List datasets owned by the authenticated user")
def list_datasets(
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> dict[str, Any]:
    rows = list_user_datasets(current_user.id)
    return {"datasets": rows, "count": len(rows)}


@router.post("/upload", response_model=DatasetUploadResponse, summary="Upload CSV or Parquet clickstream/feature dataset")
async def upload_dataset(
    request: Request,
    file: UploadFile = File(...),
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _upload_rate_guard,
) -> DatasetUploadResponse:
    """Stream-validate and persist a `.csv` or `.parquet` file to user-isolated storage."""
    req_id = getattr(request.state, "request_id", None)
    ip_addr = extract_client_ip(request)
    try:
        meta = await save_uploaded_dataset(file, owner_user_id=current_user.id)
        record_audit_event(
            event_type="DATASET_UPLOAD",
            outcome="success",
            user_id=current_user.id,
            request_id=req_id,
            ip_address=ip_addr,
            resource_type="dataset",
            resource_id=meta["dataset_id"],
            details={"filename": meta["filename"], "size_bytes": meta["file_size_bytes"], "format": meta["file_format"]},
        )
        return DatasetUploadResponse(**{k: meta[k] for k in DatasetUploadResponse.model_fields})
    except DatasetValidationError as exc:
        record_audit_event(
            event_type="DATASET_UPLOAD",
            outcome="rejected_validation",
            user_id=current_user.id,
            request_id=req_id,
            ip_address=ip_addr,
            details={"reason": str(exc)},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset upload validation failed: {type(exc).__name__}") from exc


@router.get("/{dataset_id}", response_model=DatasetInfoResponse, summary="Get dataset metadata")
def get_dataset(
    dataset_id: str,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> DatasetInfoResponse:
    try:
        meta = load_dataset_meta(dataset_id, owner_user_id=current_user.id)
        return DatasetInfoResponse(**{k: meta.get(k) for k in DatasetInfoResponse.model_fields})
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/status", response_model=DatasetStatusResponse, summary="Get dataset preparation status")
def get_dataset_status(
    dataset_id: str,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> DatasetStatusResponse:
    try:
        meta = load_dataset_meta(dataset_id, owner_user_id=current_user.id)
        return DatasetStatusResponse(**{k: meta.get(k) for k in DatasetStatusResponse.model_fields})
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{dataset_id}", response_model=DatasetDeleteResponse, summary="Delete user-owned dataset artifacts")
def remove_dataset(
    dataset_id: str,
    request: Request,
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> DatasetDeleteResponse:
    try:
        res = delete_dataset(dataset_id, owner_user_id=current_user.id)
        record_audit_event(
            event_type="DATASET_DELETE",
            outcome="success",
            user_id=current_user.id,
            request_id=getattr(request.state, "request_id", None),
            ip_address=extract_client_ip(request),
            resource_type="dataset",
            resource_id=dataset_id,
        )
        return DatasetDeleteResponse(**res)
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}/preview", summary="DuckDB-paginated dataset preview without loading full file into browser")
def preview_dataset(
    dataset_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    search: str = Query(default="", max_length=120),
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> dict[str, Any]:
    try:
        return get_dataset_preview(
            dataset_id=dataset_id,
            page=page,
            page_size=page_size,
            search=search,
            owner_user_id=current_user.id,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Preview query failed: {exc}") from exc


@router.get("/{dataset_id}/sessions", summary="Paginated reconstructed sessions and strictly prefix-masked event timelines")
def list_prepared_sessions(
    dataset_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    prefix_stage: int = Query(default=80),
    session_id: str | None = Query(default=None, max_length=128),
    current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _general_rate_guard,
) -> dict[str, Any]:
    try:
        return get_prepared_sessions(
            dataset_id=dataset_id,
            page=page,
            page_size=page_size,
            prefix_stage=prefix_stage,
            session_id=session_id,
            owner_user_id=current_user.id,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
