# Security Incident Response Runbook

## 1. Suspected Refresh Token Theft or Replay (`TOKEN_REUSE_DETECTED`)
- Backend automatically revokes the entire `family_id` on replay detection.
- Inspect `audit_events` (`WHERE event_type = 'TOKEN_REUSE_DETECTED'`), force-revoke remaining active refresh sessions for the user (`UPDATE refresh_tokens SET revoked_at = ... WHERE user_id = ?`), and notify user to rotate password.

## 2. Signing Secret Compromise (`SEQVISIONX_JWT_SECRET_KEY`)
1. Generate a new 48+ char CSPRNG signing secret and update production secret store.
2. Restart backend containers (invalidates all active JWTs and refresh tokens immediately).
3. Audit `audit_events` around suspected compromise window.

## 3. Brute-Force or Abuse Spike (`RATE_LIMIT_EXCEEDED` / `423 Locked`)
- Verify Nginx proxy `X-Forwarded-For` propagation (`SEQVISIONX_TRUSTED_PROXY_HEADERS=true`) so per-client IP rate limits isolate individual attackers rather than proxy gateway IP.
- Lower `SEQVISIONX_RATE_LIMIT_*` thresholds or block offending IPs at reverse-proxy/WAF layer.

## 4. Storage Corruption or Accidental Deletion
- Stop backend writes, inspect latest verified snapshot via `python scripts/backup_restore.py verify <snapshot_dir>`, and restore cleanly with `python scripts/backup_restore.py restore <snapshot_dir>`.
