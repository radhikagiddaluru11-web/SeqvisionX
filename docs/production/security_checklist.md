# Production Go-Live Security Checklist

- [ ] `SEQVISIONX_ENV=production` set in runtime environment.
- [ ] High-entropy >=32 char `SEQVISIONX_JWT_SECRET_KEY` injected via secrets manager (never `.env.example` text).
- [ ] `SEQVISIONX_CORS_ORIGINS` restricted strictly to production `https://` origin(s) with zero wildcards.
- [ ] `SEQVISIONX_COOKIE_SECURE=true`, `SEQVISIONX_COOKIE_SAMESITE=strict` (or `lax`), and TLS termination active.
- [ ] `SEQVISIONX_DEV_AUTO_AUTH=false` and `SEQVISIONX_EXPOSE_DOCS=false`.
- [ ] `checkpoints/` mounted read-only (`:ro`) and container runs as non-root `seqvisionx`.
- [ ] `/api/v1/seqvisionx/ready` returns `200` and `/api/v1/seqvisionx/auth/me` unauthenticated returns `401`.
- [ ] Rate limits verified (`429` + `Retry-After`) and SQLite WAL backups automated via `scripts/backup_restore.py`.
- [ ] Full Phase 18 security test suite (`pytest api/tests/test_phase18_security.py`) and regression suite passed.
