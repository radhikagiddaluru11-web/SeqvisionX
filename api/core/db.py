"""SQLite persistence layer with WAL mode, versioned migrations, audit helper, and hot backup."""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from api.core.config import PROJECT_ROOT, get_settings
from api.core.logging_config import sanitize_log_data

MIGRATIONS_DIR = PROJECT_ROOT / "api" / "migrations"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def get_db(*, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """Yield a managed SQLite connection wrapped in an explicit transaction."""
    settings = get_settings()
    conn = _connect(settings.database_path)
    try:
        conn.execute("BEGIN IMMEDIATE;" if immediate else "BEGIN;")
        yield conn
        conn.commit()
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


def run_migrations(db_path: Path | None = None) -> list[str]:
    """Apply pending *.sql migrations in lexical order and return newly applied filenames."""
    settings = get_settings()
    target = (db_path or settings.database_path).resolve()
    conn = _connect(target)
    applied: list[str] = []
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            );
            """
        )
        rows = conn.execute("SELECT name FROM schema_migrations").fetchall()
        done_names = {row["name"] for row in rows}
        for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if sql_file.name in done_names:
                continue
            version_prefix = sql_file.name.split("_", 1)[0]
            version_num = int(version_prefix)
            script = sql_file.read_text(encoding="utf-8")
            conn.executescript(script)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version_num, sql_file.name, utc_now_iso()),
            )
            applied.append(sql_file.name)
    finally:
        conn.close()
    return applied


def check_db_health() -> dict[str, Any]:
    """Verify database connectivity and applied migrations for /ready probes."""
    settings = get_settings()
    conn = _connect(settings.database_path)
    try:
        conn.execute("SELECT 1").fetchone()
        mig_count = conn.execute("SELECT COUNT(*) AS c FROM schema_migrations").fetchone()["c"]
        user_count = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
        return {
            "ok": True,
            "path": str(settings.database_path),
            "migrations_applied": int(mig_count),
            "users_count": int(user_count),
        }
    finally:
        conn.close()


def record_audit_event(
    *,
    event_type: str,
    outcome: str,
    user_id: str | None = None,
    request_id: str | None = None,
    ip_address: str | None = None,
    resource_type: str | None = None,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
    conn: sqlite3.Connection | None = None,
) -> None:
    """Persist structured audit record to both SQLite audit_events and logs/audit.log."""
    safe_details = sanitize_log_data(details or {})
    detail_json = json.dumps(safe_details, default=str) if safe_details else None
    now = utc_now_iso()

    def _insert(c: sqlite3.Connection) -> None:
        c.execute(
            """
            INSERT INTO audit_events (
                event_type, user_id, request_id, ip_address,
                resource_type, resource_id, outcome, detail_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_type,
                user_id,
                request_id,
                ip_address,
                resource_type,
                resource_id,
                outcome,
                detail_json,
                now,
            ),
        )

    if conn is not None:
        _insert(conn)
    else:
        try:
            with get_db(immediate=True) as managed:
                _insert(managed)
        except Exception:
            logging.getLogger("seqvisionx.app").exception("Failed persisting audit_event=%s", event_type)

    audit_logger = logging.getLogger("seqvisionx.audit")
    audit_logger.info(
        f"audit:{event_type}",
        extra={
            "event_type": event_type,
            "outcome": outcome,
            "user_id": user_id,
            "request_id": request_id,
            "ip_address": ip_address,
            "resource_type": resource_type,
            "resource_id": resource_id,
            "details": safe_details,
        },
    )


def backup_database(destination_path: Path, source_path: Path | None = None) -> Path:
    """Create a consistent online snapshot of the SQLite database using sqlite3.backup."""
    settings = get_settings()
    src = (source_path or settings.database_path).resolve()
    dst = destination_path.resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = _connect(src)
    dst_conn = sqlite3.connect(str(dst))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    return dst
