"""SeqVisionX FastAPI Application Entrypoint."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.dataset_routes import router as dataset_router
from api.routes.metrics_routes import router as metrics_router
from api.routes.prediction_routes import router as prediction_router
from api.services.model_registry import registry


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("seqvisionx.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading saved SeqVisionX checkpoints and preprocessing artifacts...")
    registry.load_all()
    logger.info("ModelRegistry ready (%d sklearn, %d torch models loaded).", len(registry.sklearn_models), len(registry.torch_models))
    yield


app = FastAPI(
    title="SeqVisionX API",
    description="Explainable Hybrid Platform for Early E-Commerce Purchase Prediction",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = os.getenv(
    "SEQVISIONX_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins if o.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(dataset_router, prefix="/api")
app.include_router(prediction_router, prefix="/api")
app.include_router(metrics_router, prefix="/api")
