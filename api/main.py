"""SeqVisionX Hardened Production FastAPI Application Entrypoint."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.core.config import get_settings
from api.core.db import run_migrations
from api.core.logging_config import configure_logging
from api.core.security import ACTIVE_USER_CONTEXT
from api.routes.dataset_routes import router as dataset_router
from api.routes.metrics_routes import router as metrics_router
from api.routes.prediction_routes import router as prediction_router
from api.routes.seqvisionx import seqvisionx_v1_router
from api.services.model_registry import registry
from api.services.seqvisionx.dataset_service import cleanup_expired_datasets
from api.services.seqvisionx.model_registry import phase16_registry

settings = get_settings()
logger, _audit_logger = configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_settings()
    configure_logging()
    applied = run_migrations()
    expired_cleaned = cleanup_expired_datasets()
    logger.info(
        "SeqVisionX startup initialized",
        extra={
            "environment": cfg.env,
            "migrations_applied": applied,
            "expired_cleaned": expired_cleaned,
        },
    )
    registry.load_all()
    phase16_registry.ensure_initialized()
    logger.info(
        "ModelRegistry ready",
        extra={
            "legacy_sklearn": len(registry.sklearn_models),
            "legacy_torch": len(registry.torch_models),
            "v1_models": len(phase16_registry.list_models()),
        },
    )
    yield


app = FastAPI(
    title="SeqVisionX API",
    description=(
        "Production-Hardened Multi-User Cross-Merchant Platform for Early E-Commerce Purchase Prediction "
        "(Legacy /api/* and Phase 16-18 /api/v1/seqvisionx/*)"
    ),
    version="1.8.0",
    docs_url="/docs" if settings.expose_docs else None,
    redoc_url="/redoc" if settings.expose_docs else None,
    openapi_url="/openapi.json" if settings.expose_docs else None,
    lifespan=lifespan,
)


def _apply_security_headers(response, request: Request) -> None:
    cfg = get_settings()
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if cfg.is_production and cfg.enable_hsts:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.url.path.startswith("/api/v1/seqvisionx/"):
        response.headers.setdefault("Cache-Control", "no-store")


@app.middleware("http")
async def request_context_and_hardening_middleware(request: Request, call_next):
    cfg = get_settings()
    req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
    request.state.request_id = req_id

    # Guard non-multipart JSON/form payloads from huge memory exhaustion attacks
    content_type = request.headers.get("content-type", "").lower()
    content_length_raw = request.headers.get("content-length")
    if content_length_raw and content_length_raw.isdigit():
        content_len = int(content_length_raw)
        max_allowed = (cfg.max_upload_bytes + (2 * 1024 * 1024)) if "multipart/form-data" in content_type else cfg.max_json_body_bytes
        if content_len > max_allowed:
            resp = JSONResponse(
                status_code=413,
                content={"detail": "Request payload exceeds configured limit.", "request_id": req_id},
                headers={"X-Request-ID": req_id},
            )
            _apply_security_headers(resp, request)
            return resp

    t0 = time.perf_counter()
    ctx_token = ACTIVE_USER_CONTEXT.set(None)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error in request pipeline", extra={"request_id": req_id, "path": request.url.path})
        err_resp = JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "request_id": req_id},
            headers={"X-Request-ID": req_id},
        )
        _apply_security_headers(err_resp, request)
        return err_resp
    finally:
        ACTIVE_USER_CONTEXT.reset(ctx_token)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Request-ID"] = req_id
    _apply_security_headers(response, request)
    logger.info(
        "http_request",
        extra={
            "method": request.method,
            "endpoint": request.url.path,
            "status_code": response.status_code,
            "latency_ms": round(elapsed_ms, 2),
            "request_id": req_id,
            "user_id": getattr(request.state, "user_id", None),
        },
    )
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID"],
)

app.include_router(dataset_router, prefix="/api")
app.include_router(prediction_router, prefix="/api")
app.include_router(metrics_router, prefix="/api")
app.include_router(seqvisionx_v1_router)
