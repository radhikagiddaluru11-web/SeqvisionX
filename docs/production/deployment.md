# Deployment Guide (`Dockerfile.backend`, `Review/Dockerfile.frontend`, `docker-compose.yml`, `deploy/nginx.conf`)

## Local Development Run
1. Backend:
   ```powershell
   cd "c:\Users\radhi\final year project\SeqVisionX"
   Copy-Item api\.env.example api\.env
   .venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
2. Frontend (`Review`):
   ```powershell
   cd "c:\Users\radhi\final year project\Review"
   npm.cmd run dev
   ```

## Containerised Staging / Production Deployment
1. Generate a real 48+ char secret offline:
   ```bash
   python -c "import secrets; print(secrets.token_urlsafe(48))"
   ```
2. Populate `.env` from `.env.staging.example` or `.env.production.example` (set real HTTPS domain in `SEQVISIONX_CORS_ORIGINS`).
3. Start behind Nginx reverse proxy (`docker compose up -d --build`):
   - `backend` runs Uvicorn with 2 workers as non-root user `seqvisionx`, mounts read-only `./checkpoints`, and writes persistent state into `seqvisionx_storage`, `seqvisionx_logs`, and `seqvisionx_backups`.
   - `frontend` waits until `/api/v1/seqvisionx/ready` reports healthy (`HTTP 200`), then serves the compiled SPA on port `8080` while proxying `/api/` with security headers and 105 MB body cap.
4. Terminate TLS (Let's Encrypt / cloud load balancer / TLS server block) in front of port `8080` for staging/production HTTPS.
