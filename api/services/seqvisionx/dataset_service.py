"""Phase 18 Hardened Multi-User Dataset Storage, Ownership Verification & DuckDB Inspection Service."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
from fastapi import UploadFile

from api.core.config import PROJECT_ROOT, get_settings
from api.core.db import get_db, record_audit_event, utc_now_iso
from api.core.security import get_active_user_id

TMP_DATA_ROOT = PROJECT_ROOT / "datasets" / "api_v1_tmp"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".parquet"}
ALLOWED_CONTENT_TYPES = {
    "",
    "text/csv",
    "application/csv",
    "text/plain",
    "application/vnd.ms-excel",
    "application/octet-stream",
    "application/parquet",
    "application/x-parquet",
    "application/vnd.apache.parquet",
}
CORE_RAW_EVENT_COLS = {"event_time", "event_type", "product_id"}
DATASET_ID_RE = re.compile(r"^ds16_[a-f0-9]{12}$")


class DatasetValidationError(ValueError):
    """Raised when an uploaded file fails security, format, or size validation."""


class DatasetNotFoundError(FileNotFoundError):
    """Raised when a dataset_id does not exist or is inaccessible to caller."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_dataset_id(dataset_id: str) -> str:
    clean = str(dataset_id).strip()
    if not DATASET_ID_RE.match(clean):
        raise DatasetValidationError(f"Invalid dataset_id format: '{dataset_id}'.")
    return clean


def _sanitize_owner_segment(user_id: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", user_id.strip())
    if not clean or clean in {".", ".."}:
        raise DatasetValidationError("Invalid owner user identifier.")
    return clean


def sanitize_filename(filename: str) -> str:
    if not filename or "\x00" in filename:
        raise DatasetValidationError("Invalid or empty filename.")
    norm = filename.replace("\\", "/")
    segments = [seg for seg in norm.split("/") if seg]
    if ".." in segments or len(segments) > 1 or ":" in norm:
        raise DatasetValidationError("Path traversal segments are forbidden in filename.")
    base = Path(norm).name
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", base).lstrip(".")
    if not clean:
        raise DatasetValidationError("Filename contains no valid characters.")
    ext = Path(clean).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError(f"Unsupported file type '{ext}'. Allowed formats: .csv, .parquet.")
    return clean


def _resolve_under_base(path: Path, base: Path) -> Path:
    resolved = path.resolve()
    base_resolved = base.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise DatasetValidationError("Resolved storage path escapes authorized base directory.") from exc
    return resolved


def get_user_storage_root(owner_user_id: str, root: Path | None = None) -> Path:
    settings = get_settings()
    base = (root or (settings.storage_root / "users")).resolve()
    safe_uid = _sanitize_owner_segment(owner_user_id)
    user_root = (base / safe_uid / "datasets").resolve()
    _resolve_under_base(user_root, base)
    return user_root


def _check_free_disk_space(target_dir: Path, incoming_bytes: int = 0) -> None:
    cfg = get_settings()
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    required_free = (cfg.min_free_disk_mb * 1024 * 1024) + incoming_bytes
    if usage.free < required_free:
        raise DatasetValidationError(
            "Insufficient storage capacity remaining on server to safely store upload."
        )


def _find_user_duplicate_sha(sha256_hex: str, owner_user_id: str) -> str | None:
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT dataset_id FROM datasets
            WHERE owner_user_id = ? AND sha256 = ? AND deleted_at IS NULL
            ORDER BY created_at DESC LIMIT 1
            """,
            (owner_user_id, sha256_hex),
        ).fetchone()
    return str(row["dataset_id"]) if row else None


def _duckdb_inspect_file(file_path: Path, file_format: str) -> tuple[int, list[str]]:
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=2;")
    p_sql = file_path.as_posix().replace("'", "''")
    try:
        if file_format == "parquet":
            rel_sql = f"read_parquet('{p_sql}')"
        else:
            rel_sql = f"read_csv_auto('{p_sql}', HEADER=TRUE, SAMPLE_SIZE=2048)"
        desc = con.execute(f"DESCRIBE SELECT * FROM {rel_sql}").fetchall()
        cols = [str(r[0]) for r in desc]
        cnt = int(con.execute(f"SELECT COUNT(*) FROM {rel_sql}").fetchone()[0])
        return cnt, cols
    except Exception as exc:
        raise DatasetValidationError(f"Failed to parse {file_format.upper()} file safely via DuckDB: {exc}") from exc
    finally:
        con.close()


def _resolve_dataset_record(
    dataset_id: str,
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    clean_id = validate_dataset_id(dataset_id)
    effective_user = owner_user_id if owner_user_id is not None else get_active_user_id()

    if root is not None:
        ds_dir = _resolve_under_base(root / clean_id, root)
        meta_path = ds_dir / "meta.json"
        if not meta_path.exists():
            raise DatasetNotFoundError(f"Dataset '{clean_id}' not found.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if effective_user and meta.get("owner_user_id") and meta.get("owner_user_id") != effective_user:
            raise DatasetNotFoundError(f"Dataset '{clean_id}' not found.")
        return ds_dir, meta

    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM datasets WHERE dataset_id = ? AND deleted_at IS NULL",
            (clean_id,),
        ).fetchone()

    if row is None:
        raise DatasetNotFoundError(f"Dataset '{clean_id}' not found.")

    row_owner = str(row["owner_user_id"])
    if effective_user is not None and row_owner != effective_user:
        record_audit_event(
            event_type="CROSS_TENANT_ACCESS_BLOCKED",
            outcome="denied",
            user_id=effective_user,
            resource_type="dataset",
            resource_id=clean_id,
            details={"attempted_action": "dataset_lookup"},
        )
        raise DatasetNotFoundError(f"Dataset '{clean_id}' not found.")

    ds_dir = Path(str(row["stored_path"])).resolve().parent.parent
    user_root = get_user_storage_root(row_owner)
    _resolve_under_base(ds_dir, user_root)

    meta_path = ds_dir / "meta.json"
    if not meta_path.exists():
        meta_path = ds_dir / "metadata" / "meta.json"
    if not meta_path.exists():
        raise DatasetNotFoundError(f"Dataset '{clean_id}' metadata missing.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return ds_dir, meta


async def save_uploaded_dataset(
    upload: UploadFile,
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Stream upload in chunks under user-namespaced storage, validate content/magic/DuckDB schema, persist DB record."""
    cfg = get_settings()
    resolved_owner = owner_user_id or get_active_user_id()
    if not resolved_owner:
        raise DatasetValidationError("Authenticated dataset owner is required.")

    effective_max_bytes = max_bytes if max_bytes is not None else cfg.max_upload_bytes
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise DatasetValidationError(f"Unsupported Content-Type '{content_type}'. Allowed formats: CSV and Parquet.")

    raw_name = upload.filename or ""
    safe_name = sanitize_filename(raw_name)
    ext = Path(safe_name).suffix.lower()
    fmt = "parquet" if ext == ".parquet" else "csv"

    base_dir = root.resolve() if root is not None else get_user_storage_root(resolved_owner)
    base_dir.mkdir(parents=True, exist_ok=True)
    _check_free_disk_space(base_dir)

    dataset_id = f"ds16_{uuid.uuid4().hex[:12]}"
    ds_dir = _resolve_under_base(base_dir / dataset_id, base_dir)
    orig_dir = ds_dir / "original"
    meta_dir = ds_dir / "metadata"
    proc_dir = ds_dir / "processed"
    orig_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    dest_path = orig_dir / safe_name

    hasher = hashlib.sha256()
    total_bytes = 0
    first_chunk = b""
    tail_bytes = b""

    try:
        with dest_path.open("wb") as fh:
            while True:
                chunk = await upload.read(CHUNK_BYTES)
                if not chunk:
                    break
                if total_bytes == 0:
                    first_chunk = chunk[:16]
                tail_bytes = (tail_bytes + chunk)[-16:]
                total_bytes += len(chunk)
                if total_bytes > effective_max_bytes:
                    raise DatasetValidationError(
                        f"File exceeds maximum upload size limit of {effective_max_bytes // (1024 * 1024)} MB."
                    )
                if b"\x00" in chunk and fmt == "csv":
                    raise DatasetValidationError("CSV file contains invalid NUL bytes.")
                hasher.update(chunk)
                fh.write(chunk)

        if total_bytes == 0:
            raise DatasetValidationError("Uploaded file is empty.")

        _check_free_disk_space(base_dir, 0)

        if fmt == "parquet":
            if not first_chunk.startswith(b"PAR1") or not tail_bytes.endswith(b"PAR1"):
                raise DatasetValidationError("Invalid Parquet magic header/footer bytes (expected 'PAR1').")

        row_count, cols = _duckdb_inspect_file(dest_path, fmt)
        if len(cols) == 0 or row_count <= 0:
            raise DatasetValidationError("Dataset contains 0 rows or 0 columns.")
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise

    sha_hex = hasher.hexdigest()
    dup_id = _find_user_duplicate_sha(sha_hex, resolved_owner) if root is None else None
    missing_core = sorted(CORE_RAW_EVENT_COLS - set(cols))
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    expires_iso = (now_dt + timedelta(hours=cfg.temp_file_ttl_hours)).isoformat()

    meta = {
        "dataset_id": dataset_id,
        "owner_user_id": resolved_owner,
        "filename": safe_name,
        "file_format": fmt,
        "source_path": str(dest_path),
        "file_size_bytes": int(total_bytes),
        "row_count": int(row_count),
        "column_count": int(len(cols)),
        "columns": cols,
        "missing_core_columns": missing_core,
        "sha256": sha_hex,
        "sha256_prefix": sha_hex[:12],
        "duplicate_upload_detected": dup_id is not None,
        "duplicate_of_dataset_id": dup_id,
        "upload_status": "duplicate_reused" if dup_id is not None else "uploaded",
        "status": "uploaded",
        "prepared": False,
        "prepared_rows": None,
        "detected_schema_family": None,
        "recommended_model_id": None,
        "created_at_utc": now_iso,
        "updated_at_utc": now_iso,
        "expires_at_utc": expires_iso,
    }
    meta_json = json.dumps(meta, indent=2)
    (ds_dir / "meta.json").write_text(meta_json, encoding="utf-8")
    (meta_dir / "meta.json").write_text(meta_json, encoding="utf-8")

    if root is None:
        with get_db(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO datasets (
                    dataset_id, owner_user_id, filename, stored_path, processed_path,
                    file_format, size_bytes, sha256, row_count, column_count,
                    validation_status, created_at, updated_at, expires_at
                ) VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, 'uploaded', ?, ?, ?)
                """,
                (
                    dataset_id,
                    resolved_owner,
                    safe_name,
                    str(dest_path),
                    fmt,
                    int(total_bytes),
                    sha_hex,
                    int(row_count),
                    int(len(cols)),
                    now_iso,
                    now_iso,
                    expires_iso,
                ),
            )
    return meta


def load_dataset_meta(
    dataset_id: str,
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    _ds_dir, meta = _resolve_dataset_record(dataset_id, owner_user_id=owner_user_id, root=root)
    return meta


def update_dataset_meta(
    dataset_id: str,
    updates: dict[str, Any],
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    ds_dir, meta = _resolve_dataset_record(dataset_id, owner_user_id=owner_user_id, root=root)
    meta.update(updates)
    now_iso = _utc_now_iso()
    meta["updated_at_utc"] = now_iso

    payload = json.dumps(meta, indent=2)
    tmp_meta = ds_dir / "meta.json.tmp"
    tmp_meta.write_text(payload, encoding="utf-8")
    tmp_meta.replace(ds_dir / "meta.json")
    if (ds_dir / "metadata").exists():
        (ds_dir / "metadata" / "meta.json").write_text(payload, encoding="utf-8")

    if root is None:
        feat_p = ds_dir / "prepared_features.parquet"
        proc_path = str(feat_p) if feat_p.exists() else None
        with get_db(immediate=True) as conn:
            conn.execute(
                """
                UPDATE datasets
                SET validation_status = ?,
                    processed_path = COALESCE(?, processed_path),
                    session_count = COALESCE(?, session_count),
                    detected_platform = COALESCE(?, detected_platform),
                    updated_at = ?
                WHERE dataset_id = ?
                """,
                (
                    str(meta.get("status", "uploaded")),
                    proc_path,
                    meta.get("prepared_rows"),
                    meta.get("detected_schema_family"),
                    now_iso,
                    meta["dataset_id"],
                ),
            )
    return meta


def get_dataset_dir(
    dataset_id: str,
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> Path:
    ds_dir, _meta = _resolve_dataset_record(dataset_id, owner_user_id=owner_user_id, root=root)
    return ds_dir


def list_user_datasets(owner_user_id: str) -> list[dict[str, Any]]:
    """Return metadata records strictly belonging to owner_user_id (newest first)."""
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT dataset_id, filename, file_format, size_bytes, row_count, column_count,
                   detected_platform, validation_status, created_at, updated_at, expires_at
            FROM datasets
            WHERE owner_user_id = ? AND deleted_at IS NULL
            ORDER BY created_at DESC
            """,
            (owner_user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_dataset(
    dataset_id: str,
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    ds_dir, _meta = _resolve_dataset_record(dataset_id, owner_user_id=owner_user_id, root=root)
    files = list(ds_dir.rglob("*"))
    n_files = sum(1 for f in files if f.is_file())
    shutil.rmtree(ds_dir)
    if root is None:
        with get_db(immediate=True) as conn:
            conn.execute(
                "UPDATE datasets SET deleted_at = ?, updated_at = ? WHERE dataset_id = ?",
                (_utc_now_iso(), _utc_now_iso(), ds_dir.name),
            )
    return {
        "dataset_id": ds_dir.name,
        "deleted": True,
        "removed_artifacts_count": int(n_files),
        "message": f"Deleted dataset '{ds_dir.name}' and its {n_files} artifact(s).",
    }


def cleanup_expired_datasets() -> int:
    """Remove expired dataset files and mark rows deleted in SQLite."""
    now_iso = _utc_now_iso()
    cleaned = 0
    with get_db(immediate=True) as conn:
        rows = conn.execute(
            """
            SELECT dataset_id, owner_user_id, stored_path FROM datasets
            WHERE deleted_at IS NULL AND expires_at IS NOT NULL AND expires_at < ?
            """,
            (now_iso,),
        ).fetchall()
        for row in rows:
            ds_id = str(row["dataset_id"])
            stored = Path(str(row["stored_path"]))
            ds_dir = stored.parent.parent
            if ds_dir.exists():
                shutil.rmtree(ds_dir, ignore_errors=True)
            conn.execute(
                "UPDATE datasets SET deleted_at = ?, updated_at = ? WHERE dataset_id = ?",
                (now_iso, now_iso, ds_id),
            )
            cleaned += 1
    return cleaned


def get_dataset_preview(
    dataset_id: str,
    page: int = 1,
    page_size: int = 25,
    search: str = "",
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Return DuckDB-paginated rows for owner-verified dataset."""
    import math

    _ds_dir, meta = _resolve_dataset_record(dataset_id, owner_user_id=owner_user_id, root=root)
    src = Path(meta["source_path"])
    fmt = meta["file_format"]
    cols: list[str] = meta["columns"]
    p_sql = src.as_posix().replace("'", "''")
    rel = f"read_parquet('{p_sql}')" if fmt == "parquet" else f"read_csv_auto('{p_sql}', HEADER=TRUE)"

    page_i = max(1, int(page))
    size_i = max(1, min(100, int(page_size)))
    offset = (page_i - 1) * size_i

    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=2;")
    try:
        where_sql = ""
        params: list[Any] = []
        clean_search = (search or "").strip()
        if clean_search and cols:
            concat_expr = " || ' ' || ".join(f'COALESCE(CAST("{c}" AS VARCHAR), \'\')' for c in cols[:12])
            where_sql = f" WHERE LOWER({concat_expr}) LIKE LOWER(?)"
            params.append(f"%{clean_search}%")

        total_rows = int(con.execute(f"SELECT COUNT(*) FROM {rel}{where_sql}", params).fetchone()[0])
        total_pages = max(1, int(math.ceil(total_rows / size_i))) if total_rows > 0 else 1
        cur = con.execute(f"SELECT * FROM {rel}{where_sql} LIMIT {size_i} OFFSET {offset}", params)
        rows_raw = cur.fetchall()
        rows_out = []
        for r in rows_raw:
            rows_out.append(
                {cols[j]: (None if r[j] is None else (r[j] if isinstance(r[j], (int, float, bool)) else str(r[j]))) for j in range(len(cols))}
            )

        return {
            "dataset_id": meta["dataset_id"],
            "page": page_i,
            "page_size": size_i,
            "total_rows": total_rows,
            "total_pages": total_pages,
            "columns": cols,
            "rows": rows_out,
        }
    finally:
        con.close()


def get_prepared_sessions(
    dataset_id: str,
    page: int = 1,
    page_size: int = 25,
    prefix_stage: int = 80,
    session_id: str | None = None,
    *,
    owner_user_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Return paginated prepared session summaries and prefix-truncated events for verified owner."""
    import math
    import pandas as pd

    ds_dir, _meta = _resolve_dataset_record(dataset_id, owner_user_id=owner_user_id, root=root)
    feat_p = ds_dir / "prepared_features.parquet"
    if not feat_p.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset_id}' has not been prepared yet. Call POST /api/v1/seqvisionx/datasets/{dataset_id}/prepare first."
        )

    stage = int(prefix_stage)
    if stage not in (20, 40, 60, 80):
        raise ValueError("prefix_stage must be one of 20, 40, 60, 80.")

    ev_p = ds_dir / "prepared_session_events.parquet"
    page_i = max(1, int(page))
    size_i = max(1, min(100, int(page_size)))
    offset = (page_i - 1) * size_i

    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='2GB'; SET threads=2;")
    try:
        fp_sql = feat_p.as_posix().replace("'", "''")
        total_sessions = int(con.execute(f"SELECT COUNT(DISTINCT session_id) FROM read_parquet('{fp_sql}')").fetchone()[0])
        total_pages = max(1, int(math.ceil(total_sessions / size_i))) if total_sessions > 0 else 1

        sess_rows = con.execute(
            f"""
            SELECT
                session_id,
                CAST(MAX(prefix_len) AS INTEGER) AS max_observed_len,
                CAST(MAX(n_views) AS INTEGER) AS n_views,
                CAST(MAX(n_carts) AS INTEGER) AS n_carts,
                CAST(MAX(prefix_duration_sec) AS DOUBLE) AS duration_sec,
                CAST(MAX(cat_avail_flag) AS DOUBLE) > 0 AS cat_available,
                CAST(MAX(brand_avail_flag) AS DOUBLE) > 0 AS brand_available,
                CAST(MAX(price_avail_flag) AS DOUBLE) > 0 AS price_available,
                CAST(MAX(u_prior_7d_sessions) AS INTEGER) AS prior_7d_sessions
            FROM read_parquet('{fp_sql}')
            WHERE prefix_stage = ?
            GROUP BY session_id
            ORDER BY session_id
            LIMIT {size_i} OFFSET {offset}
            """,
            [stage],
        ).fetchall()

        sessions_list = [
            {
                "session_id": str(r[0]),
                "observed_events_at_stage": int(r[1]),
                "n_views": int(r[2]),
                "n_carts": int(r[3]),
                "duration_sec": round(float(r[4] or 0.0), 2),
                "prefix_stage": stage,
                "cat_available": bool(r[5]),
                "brand_available": bool(r[6]),
                "price_available": bool(r[7]),
                "prior_history_available": int(r[8] or 0) > 0,
            }
            for r in sess_rows
        ]
    finally:
        con.close()

    selected_sid = session_id or (sessions_list[0]["session_id"] if sessions_list else None)
    selected_detail = None
    if selected_sid and ev_p.exists():
        df_s = pd.read_parquet(ev_p, filters=[("session_id", "=", str(selected_sid))]).sort_values("step").reset_index(drop=True)
        if len(df_s) > 0:
            L_pre = int(df_s["total_pre_purchase_events"].iloc[0])
            k = max(1, min(L_pre, int(round((float(stage) / 100.0) * L_pre))))
            vis = df_s.iloc[:k]
            hidden_future = max(0, L_pre - k)
            dur_obs = max(0.0, float(vis["ts_epoch"].iloc[-1] - vis["ts_epoch"].iloc[0])) if k >= 2 else 0.0
            events_out = [
                {
                    "step": int(row.step),
                    "event_time": str(row.event_time),
                    "event_type": str(row.event_type),
                    "product_id": int(row.product_id),
                    "category_code": (None if pd.isna(row.category_code) else str(row.category_code)),
                    "brand": (None if pd.isna(row.brand) else str(row.brand)),
                    "price": (None if pd.isna(row.price) else float(row.price)),
                    "inter_event_sec": float(row.inter_event_sec),
                }
                for row in vis.itertuples(index=False)
            ]
            selected_detail = {
                "session_id": str(selected_sid),
                "prefix_stage": stage,
                "observed_events_count": int(k),
                "hidden_future_events_count": int(hidden_future),
                "duration_sec": round(dur_obs, 2),
                "has_cart_observed": any(ev["event_type"] == "cart" for ev in events_out),
                "prior_history_available": bool(df_s["has_prior_history"].iloc[0]),
                "prior_7d_sessions": int(df_s["prior_7d_sessions"].iloc[0]),
                "catalogue_availability": {
                    "category": bool(df_s["cat_available"].iloc[0]),
                    "brand": bool(df_s["brand_available"].iloc[0]),
                    "price": bool(df_s["price_available"].iloc[0]),
                },
                "timeline_source": "prepared_causal_session_events",
                "events": events_out,
            }

    return {
        "dataset_id": dataset_id,
        "page": page_i,
        "page_size": size_i,
        "total_sessions": total_sessions,
        "total_pages": total_pages,
        "prefix_stage": stage,
        "sessions": sessions_list,
        "selected_session": selected_detail,
    }
