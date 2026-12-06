# Authentication Design (`api/core/security.py`, `api/routes/seqvisionx/auth.py`)

## Password Hashing
- Passwords are hashed using **Argon2id** (`argon2-cffi`, `time_cost=2`, `memory_cost=65536`, `parallelism=2`).
- Passwords must be 8–128 characters containing uppercase, lowercase, and numeric characters.
- Failed logins increment `users.failed_login_attempts`; after `SEQVISIONX_MAX_FAILED_LOGIN_ATTEMPTS` (default `5`), login locks for `SEQVISIONX_LOCKOUT_MINUTES` (default `15`) returning `HTTP 423 Locked`.
- Wrong email and wrong password both return generic `Invalid email or password.` (`HTTP 401`) to prevent account enumeration.

## Tokens, Cookies & Refresh Rotation
- **Access Tokens:** Short-lived JWTs (`HS256`, default 15 minutes) containing `sub`, `email`, `role`, `typ="access"`, `jti`, `iat`, and `exp`.
- **Refresh Tokens:** Signed `HS256` tokens (`typ="refresh"`, default 7 days) stored only as SHA-256 digests (`refresh_tokens.token_hash`) keyed by `jti` and `family_id`.
- **Token Rotation & Reuse Detection:** `/api/v1/seqvisionx/auth/refresh` revokes the used refresh token (`replaced_by_jti`) and issues a replacement inside the same `family_id`. Presenting a previously revoked refresh token immediately revokes all tokens in that `family_id` and records `TOKEN_REUSE_DETECTED`.
- **Browser Cookie Delivery:** `seqvisionx_access` and `seqvisionx_refresh` use `HttpOnly=True`, `SameSite=Lax|Strict|None`, and `Secure=True` in `staging`/`production`. Mutating cookie requests enforce a double-submit `X-CSRF-Token` header matching `seqvisionx_csrf`. Sensitive tokens are never persisted to browser `localStorage`.
