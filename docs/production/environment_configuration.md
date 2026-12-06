# Environment Configuration (`api/core/config.py`)

## Supported Environments (`SEQVISIONX_ENV`)
- `development`: Local debugging (`localhost` CORS defaults, optional API docs, secure cookie flag `false` over HTTP).
- `testing`: Automated test profile (`SEQVISIONX_DEV_AUTO_AUTH` forbidden).
- `staging`: Pre-production mirror requiring strong `>=32`-char `SEQVISIONX_JWT_SECRET_KEY`, explicit `SEQVISIONX_CORS_ORIGINS` (no `*`), and `SEQVISIONX_COOKIE_SECURE=true` (unless `SEQVISIONX_ALLOW_INSECURE_STAGING_HTTP=true` for local proxy smoke tests).
- `production`: Fail-fast strict enforcement. Startup raises `ConfigurationError` if:
  - `SEQVISIONX_JWT_SECRET_KEY` is missing, `<32` characters, low-entropy, or matches known placeholder/dev keys.
  - `SEQVISIONX_CORS_ORIGINS` is empty, contains `*`, uses `http://`, or references `localhost` / `127.0.0.1`.
  - `SEQVISIONX_COOKIE_SECURE` is `false`, `SameSite=None` without `Secure`, or `SEQVISIONX_DEV_AUTO_AUTH=true`.

## Templates
Never commit `.env` or `api/.env`. Copy `api/.env.example`, `.env.example`, `.env.staging.example`, `.env.production.example`, and `Review/.env.example` for target deployments.
