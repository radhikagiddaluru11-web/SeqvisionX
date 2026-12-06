# SeqVisionX Phase 18 Security Hardening Report

- **Authentication:** Argon2id password hashing (`argon2-cffi`) + signed HS256 JWTs + SHA-256-hashed rotating refresh tokens with reuse replay detection (`api/core/security.py`).
- **CSRF & Browser Delivery:** `HttpOnly`, `SameSite` session cookies (`seqvisionx_access`, `seqvisionx_refresh`) + double-submit `X-CSRF-Token` validation (`api/core/security.py`).
- **Tenant Isolation:** SQLite foreign-key ownership (`datasets.owner_user_id`), `ACTIVE_USER_CONTEXT`, and user-namespaced storage `storage/users/{user_id}/datasets/{dataset_id}/`. Cross-tenant probes returned HTTP `404` across all dataset/predict/explain/compare/monitoring routes.
- **Abuse Controls:** SQLite distributed sliding-window rate limiter triggered HTTP `429` in live check; JSON request body size limit (`413`), upload extension/MIME/magic/DuckDB validation, and bounded concurrency slots (`acquire_heavy_slot`).
- **HTTP Headers & Redaction:** Emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cache-Control: no-store`, and `X-Request-ID` with automatic log redaction for secrets and raw row payloads.
