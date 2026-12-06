"""Phase 16/18 `/api/v1/seqvisionx` Versioned API Router Bundle with Authentication & Readiness."""

from __future__ import annotations

import os
import uuid

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from api.core.config import get_settings
from api.core.db import check_db_health
from api.routes.seqvisionx.auth import router as auth_router
from api.routes.seqvisionx.datasets import router as datasets_router
from api.routes.seqvisionx.explanations import router as explanations_router
from api.routes.seqvisionx.models import router as models_router
from api.routes.seqvisionx.monitoring import router as monitoring_router
from api.routes.seqvisionx.predictions import router as predictions_router
from api.routes.seqvisionx.profiling import router as profiling_router
from api.routes.seqvisionx.schemas import router as schemas_router
from api.services.seqvisionx.model_registry import phase16_registry


def get_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    return str(rid) if rid else f"req_{uuid.uuid4().hex[:12]}"


seqvisionx_v1_router = APIRouter(prefix="/api/v1/seqvisionx")


@seqvisionx_v1_router.get("/health", tags=["SeqVisionX v1 Health"])
def seqvisionx_v1_health() -> dict[str, object]:
    """Liveness check returning safe non-sensitive API status and lazy registry counts."""
    specs = phase16_registry.list_models()
    avail = [s.model_id for s in specs if s.model_status == "available"]
    loaded = [s.model_id for s in specs if s.model_id in phase16_registry._loaded_bundles]
    default_id, policy = phase16_registry.get_default_model_id()
    return {
        "status": "ok",
        "api_version": "v1",
        "experimental_family": "seqvisionx-di-v15.1",
        "total_registered_models": len(specs),
        "available_models_count": len(avail),
        "cached_in_memory_count": len(loaded),
        "cached_model_ids": loaded,
        "default_model_id": default_id,
        "default_selection_policy": policy,
    }


@seqvisionx_v1_router.get("/ready", tags=["SeqVisionX v1 Health"])
def seqvisionx_v1_ready() -> JSONResponse:
    """Readiness probe verifying DB connectivity, schema migrations, writable storage, and indexed models."""
    cfg = get_settings()
    try:
        db_status = check_db_health()
        cfg.storage_root.mkdir(parents=True, exist_ok=True)
        probe_path = cfg.storage_root / ".ready_probe"
        probe_path.write_text("ok", encoding="utf-8")
        probe_path.unlink(missing_ok=True)
        models = phase16_registry.list_models()
        ready = bool(db_status.get("ok") and db_status.get("migrations_applied", 0) >= 1 and len(models) > 0 and os.access(cfg.storage_root, os.W_OK))
        code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(
            status_code=code,
            content={
                "status": "ready" if ready else "not_ready",
                "environment": cfg.env,
                "database": {"ok": bool(db_status.get("ok")), "migrations_applied": db_status.get("migrations_applied")},
                "storage_writable": True,
                "models_indexed": len(models),
            },
        )
    except Exception as exc:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "not_ready",
                "environment": cfg.env,
                "error": type(exc).__name__,
            },
        )


seqvisionx_v1_router.include_router(auth_router)
seqvisionx_v1_router.include_router(datasets_router)
seqvisionx_v1_router.include_router(profiling_router)
seqvisionx_v1_router.include_router(schemas_router)
seqvisionx_v1_router.include_router(predictions_router)
seqvisionx_v1_router.include_router(explanations_router)
seqvisionx_v1_router.include_router(models_router)
seqvisionx_v1_router.include_router(monitoring_router)
