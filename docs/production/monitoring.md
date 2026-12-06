# Observability, Logging & Drift Monitoring

## Health & Readiness Probes
- **Liveness (`/api/v1/seqvisionx/health`):** Safe process status, API version, lazy model registry counts.
- **Readiness (`/api/v1/seqvisionx/ready`):** Verifies SQLite connectivity, applied schema migrations, writable `SEQVISIONX_STORAGE_ROOT`, and indexed model inventory (`HTTP 200` when ready, `HTTP 503` otherwise).

## Structured Logs & Audit Trail (`api/core/logging_config.py`)
- **Application Log (`logs/app.log` + stdout):** Single-line JSON logs with `timestamp`, `level`, `request_id`, `user_id`, `method`, `endpoint`, `status_code`, and `latency_ms`. Recursive sanitizer redacts `password`, `secret`, `token`, `authorization`, `cookie`, `jwt`, `csrf`, and `raw_rows`/`records`.
- **Audit Log (`logs/audit.log` + SQLite `audit_events`):** Records registrations, logins, lockouts, token refresh/reuse detection, logouts, rate-limit violations, RBAC denials, cross-tenant blocks, uploads, preparations, deletions, predictions, explanations, model comparisons, and drift evaluations.

## ML Drift Monitoring (`api/services/seqvisionx/monitoring_service.py`)
- Evaluates feature missingness, feature PSI, prediction PSI, calibration ECE, and prevalence shift per user and merchant ID without automatic online retraining (`automatic_retraining_on_drift_allowed=false`).
