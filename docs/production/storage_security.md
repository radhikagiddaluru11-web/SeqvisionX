# Storage & Upload Security (`api/services/seqvisionx/dataset_service.py`)

## Namespaced Directory Hierarchy
Each dataset resides exclusively inside:
`storage/users/{sanitized_user_id}/datasets/{ds16_<hex12>}/`
- `original/<safe_filename>` — streamed uploaded CSV/Parquet
- `processed/` & `prepared_*.parquet` — DuckDB/Pandas prefix outputs
- `metadata/meta.json` — mirrored local metadata alongside authoritative SQLite `datasets` row

## Upload & Path Hardening Controls
1. **Path Traversal Defence:** Rejects `..`, `/`, `\`, drive prefixes (`:`), NUL bytes, and validates `Path.resolve().relative_to(base.resolve())` on every read/write/delete.
2. **File Type Verification:** Enforces extension allowlist (`.csv`, `.parquet`), MIME content-type allowlist, NUL-byte rejection in CSV streams, and Parquet `PAR1` header + footer magic-byte validation followed by DuckDB schema/row-count inspection (`0` rows/cols rejected).
3. **Upload & Storage Quotas:** Streams uploads in 1 MB chunks, aborting immediately and cleaning partial files if exceeding `SEQVISIONX_MAX_UPLOAD_MB` (default `100` MB) or if free disk drops below `SEQVISIONX_MIN_FREE_DISK_MB`.
4. **Lifecycle Cleanup:** Temporary uploads carry `expires_at` (`SEQVISIONX_TEMP_FILE_TTL_HOURS`, default `24h`). Expired datasets are purged on startup and via `cleanup_expired_datasets()`.
