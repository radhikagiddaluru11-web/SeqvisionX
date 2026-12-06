# SeqVisionX — Phase 18 Initial Security & Deployment Readiness Audit

**Audit Date:** 2026-12-06  
**Scope:** Full repository inspection prior to Phase 18 hardening (`SeqVisionX/api/`, `Review/`, storage layout, configuration, logging, test suites, and Phase 10–17 checkpoints).

---

## 1. Executive Summary

Prior to Phase 18, SeqVisionX operated as a single-tenant research & interactive demo platform (Phases 10–17). While ML models, DuckDB/Parquet pipelines, versioned `/api/v1/seqvisionx/*` endpoints, and the `Review` Liquid Glass frontend function cleanly in local development, the system lacks foundational production controls required for multi-user hosting, data isolation, operational observability, and fail-safe configuration.

---

## 2. Identified Security Weaknesses & Deployment Gaps

| Area | Current State Observed | Risk Severity | Phase 18 Remediation |
|---|---|---|---|
| **Authentication & Sessions** | Zero authentication on backend (`api/`) or frontend (`Review/`). No user accounts, password hashing, JWT/session cookies, or `/auth/*` endpoints. | **Critical** | Add Argon2id user accounts, short-lived JWT access tokens + rotating refresh tokens stored as `HttpOnly`, `SameSite` cookies (plus double-submit CSRF cookie & Bearer header support). |
| **Multi-User Data Isolation** | `api/services/seqvisionx/dataset_service.py` saves uploads to global `datasets/api_v1_tmp/{dataset_id}/` backed only by unowned `meta.json`. Any caller knowing a `ds16_*` ID can inspect, prepare, predict on, explain, or `DELETE` any dataset. `monitoring_service.py` keeps merchant drift snapshots in process-wide memory. | **Critical** | Enforce SQLite ownership (`datasets.owner_user_id`), move storage to user-namespaced `storage/users/{user_id}/datasets/{dataset_id}/`, scope monitoring state per user, return `404`/`403` across tenant boundaries without leaking existence. |
| **Persistence & Transactions** | Dataset metadata lives in flat `meta.json` files; prediction metadata and user preferences are ephemeral. No schema versioning or migrations. | **High** | Add SQLite (WAL mode) persistent store with versioned SQL migrations (`api/migrations/001_initial.sql`) for `users`, `refresh_tokens`, `datasets`, `predictions_meta`, `audit_events`, `rate_limits`, `user_preferences`. |
| **Rate Limiting & DoS Protection** | No rate limits on auth or expensive ML/upload endpoints (`/prepare`, `/predict`, `/explain`, `/upload`). Multiple concurrent heavy calls can exhaust CPU/8 GB RAM or disk. | **High** | Implement SQLite-backed sliding-window distributed rate limiter (multi-worker safe), async concurrency semaphores for heavy inference/profiling/prep, request-body byte caps, upload size & free-disk checks, and strict upload content validation. |
| **Configuration & Fail-Fast** | `api/main.py` defaults permissive localhost CORS (`http://localhost:5173,...`). `api/.env.example` documents only `SEQVISIONX_CORS_ORIGINS`. No environment separation (`development`, `testing`, `staging`, `production`) or startup secret validation. | **High** | Centralise Pydantic settings in `api/core/config.py`; fail startup immediately in `staging`/`production` on missing/weak secrets, wildcard CORS, disabled cookie security, or dev-only flags. |
| **HTTP Security Headers** | Only `X-Request-ID` header emitted on responses. Missing `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control: no-store` on sensitive endpoints, and HSTS in production. | **Medium** | Add security header middleware in `api/main.py` + Nginx reverse-proxy headers in `deploy/nginx.conf`. |
| **Logging & Audit Trail** | Standard/uvicorn plain-text logs without structured JSON formatting, sensitive field redaction, or separate persistent audit logging. | **Medium** | Implement structured JSON application logger with token/password redaction filter + immutable DB/file audit log (`audit_events` + `logs/audit.log`). |
| **Deployment & Operations** | Only dev setup guide `DEPLOYMENT.md` exists. No Dockerfiles, `docker-compose.yml`, Nginx proxy config, `/ready` probe, backup/restore script, or `.gitignore` coverage for `storage/`, `*.db`, `backups/`, `logs/`. | **High** | Deliver containerisation (`Dockerfile.backend`, `Review/Dockerfile.frontend`, `docker-compose.yml`, `deploy/nginx.conf`), `/ready` check, `scripts/backup_restore.py`, updated `.gitignore`, and 11 operational docs in `docs/production/`. |

---

## 3. Preservation Commitments

The following research assets and compatibility contracts remain untouched throughout Phase 18:
- **Frozen Research Checkpoints & Reports:** Phases 9–15 models (`checkpoints/optimization/*`, `checkpoints/external/*`, `checkpoints/domain_invariant/*`), Phase 16 calibrators (`checkpoints/api/phase16_calibrators/*`), and evaluation reports (`results/evaluation/phase10..17`).
- **ML Inference Logic & Thresholds:** `model_registry.py`, `inference_service.py`, `explanation_service.py`, `feature_service.py` behaviour, metrics, and thresholds remain preserved (wrapped with auth, ownership, concurrency/rate guards, and metadata persistence).
- **Legacy Routes:** Legacy `/api/health`, `/api/model-metrics`, `/api/model-information`, and `/api/datasets`/`/api/predict` compatibility paths remain intact.
- **UI Design Language:** Existing `Review` Liquid Glass aesthetic and views are preserved, augmented strictly with authentication (`Login`, `Register`), session handling, account controls, and protected routing.

---

## 4. Phase 18 Target Implementation Plan

1. **Dependencies:** Install vetted libraries (`argon2-cffi`, `PyJWT`) into `.venv` and update `api/requirements.txt`.
2. **Core Config, Logging & Database:** `api/core/config.py`, `api/core/logging_config.py`, `api/core/db.py`, `api/migrations/001_initial.sql`.
3. **Security, Auth & Resource Guards:** `api/core/security.py`, `api/core/rate_limiter.py`, `api/routes/seqvisionx/auth.py`.
4. **User-Scoped Storage & Hardened API:** Refactor `dataset_service.py` and `monitoring_service.py` for strict user isolation; harden uploads & all `/api/v1/seqvisionx/*` endpoints; add `/api/v1/seqvisionx/ready` and security headers in `api/main.py`.
5. **Frontend Integration (`Review`):** Cookie + CSRF auth client (`src/api/client.ts`, `src/api/auth.ts`), `AuthContext` / `SeqVisionContext`, `LoginPage`, `RegisterPage`, `ProtectedRoute`, and header/sidebar account controls.
6. **Deployment, Backups & Docs:** `.gitignore`, root & staging/production `.env.example` templates, Dockerfiles, `docker-compose.yml`, `deploy/nginx.conf`, `scripts/backup_restore.py`, and `docs/production/` (11 documents).
7. **Verification & Reporting:** Comprehensive security tests (`api/tests/test_phase18_security.py`), authenticated updates to Phase 16 tests, benchmark/resource/backup evaluator (`src/evaluation/phase18_validator.py`) generating all Phase 18 artifacts under `results/evaluation/phase18/`, frontend Vitest + production Vite build, and full backend pytest regression pass.
