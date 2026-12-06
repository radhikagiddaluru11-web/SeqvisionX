# SeqVisionX Production Architecture

## Overview
SeqVisionX separates its ML research artifacts from its hardened multi-user web platform:
- **Reverse Proxy & SPA (`Review`):** Nginx (`deploy/nginx.conf`) serves the static React/TypeScript Liquid Glass frontend and proxies `/api/*` requests to Uvicorn/FastAPI (`api/main.py`) with security headers and proxy IP/scheme headers (`X-Forwarded-For`, `X-Forwarded-Proto`).
- **Application Layer (`api/main.py`):** FastAPI `1.8.0` exposing `/api/v1/seqvisionx/*` (authenticated workspace endpoints + `/auth/*`, `/health`, `/ready`) while preserving legacy `/api/*` endpoints.
- **Persistence (`api/core/db.py`):** SQLite in WAL mode (`PRAGMA foreign_keys = ON`, `PRAGMA busy_timeout = 5000`) managed via lexical SQL migrations (`api/migrations/001_initial.sql`).
- **Tenant Storage (`api/services/seqvisionx/dataset_service.py`):** User-namespaced local object storage (`storage/users/{owner_user_id}/datasets/{dataset_id}/{original,processed,metadata}/`).
- **ML Serving & Explainability:** Read-only frozen model checkpoints (`checkpoints/domain_invariant/`, `checkpoints/optimization/`, `checkpoints/external/`, `checkpoints/api/phase16_calibrators/`) lazy-loaded via `phase16_registry`, guarded by bounded `asyncio.Semaphore` concurrency slots and DuckDB memory/thread caps (`2GB`, `2 threads`).
