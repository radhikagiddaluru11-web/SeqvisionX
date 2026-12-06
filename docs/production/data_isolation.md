# Multi-User Data Isolation

## Database-Level Ownership
- Every uploaded dataset is persisted in SQLite `datasets` with a non-null foreign key `owner_user_id -> users(id)`.
- Prediction summaries (`predictions_meta`) and merchant drift snapshots (`monitoring_snapshots`) store `user_id` and query strictly `WHERE user_id = ?`.
- Duplicate SHA-256 detection searches only datasets owned by the uploading user so tenants cannot probe whether another user uploaded an identical file.

## Request-Context Enforcement
- `get_authenticated_user` validates the caller's token/cookie and binds `user.id` into `ACTIVE_USER_CONTEXT` (`contextvars.ContextVar`) for the duration of the request.
- `dataset_service._resolve_dataset_record` validates `owner_user_id` on every metadata read, update, preview, session inspect, preparation, prediction, explanation, monitoring batch evaluation, and delete call.
- Cross-tenant dataset requests emit `CROSS_TENANT_ACCESS_BLOCKED` in `audit_events` and return `HTTP 404 Not Found` without exposing filenames, sizes, or existence.
- In `Review`, local UI metadata cache keys incorporate `user.id` (`seqvisionx_review_state_v1:{user.id}`) and state clears immediately on logout.
