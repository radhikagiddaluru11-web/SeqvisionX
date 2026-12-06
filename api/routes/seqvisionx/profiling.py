"""Phase 16/18 Authenticated Dataset Profiling Route."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.core.config import get_settings
from api.core.rate_limiter import acquire_heavy_slot, rate_limit_dependency
from api.core.security import CurrentUser, get_authenticated_user
from api.schemas.seqvisionx.dataset import DatasetProfileResponse
from api.services.seqvisionx.dataset_service import DatasetNotFoundError, DatasetValidationError
from api.services.seqvisionx.profiling_service import profile_dataset

router = APIRouter(prefix="/datasets", tags=["SeqVisionX v1 Profiling"])

_heavy_rate_guard = rate_limit_dependency(
    "heavy_compute",
    limit_getter=lambda: get_settings().rate_limit_heavy_per_min,
)


@router.get("/{dataset_id}/profile", response_model=DatasetProfileResponse, summary="Out-of-core dataset profiling via DuckDB")
async def get_dataset_profile(
    dataset_id: str,
    _current_user: CurrentUser = Depends(get_authenticated_user),
    _rl: None = _heavy_rate_guard,
) -> DatasetProfileResponse:
    """Compute exact row, missingness, duplicate, event, and session statistics for an owned dataset."""
    sem = await acquire_heavy_slot()
    try:
        return DatasetProfileResponse(**profile_dataset(dataset_id))
    except DatasetValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Dataset profiling failed: {exc}") from exc
    finally:
        sem.release()
