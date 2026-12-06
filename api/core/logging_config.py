"""Structured JSON application logging and separate redacted audit logging."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from api.core.config import get_settings

_SENSITIVE_KEY_TOKENS = (
    "password",
    "secret",
    "token",
    "authorization",
    "cookie",
    "jwt",
    "csrf",
    "api_key",
    "raw_rows",
    "records",
    "hash",
)


def sanitize_log_data(value: Any, *, key_hint: str = "") -> Any:
    """Recursively redact secrets, tokens, passwords, and raw dataset row payloads."""
    lower_key = key_hint.lower()
    if any(tok in lower_key for tok in _SENSITIVE_KEY_TOKENS):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): sanitize_log_data(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 25:
            return f"[LIST len={len(value)}]"
        return [sanitize_log_data(item, key_hint=key_hint) for item in value]
    if isinstance(value, str) and value.lower().startswith("bearer "):
        return "Bearer [REDACTED]"
    return value


class JsonLogFormatter(logging.Formatter):
    """Emit single-line JSON log records with automatic secret redaction."""

    _RESERVED_ATTRS = {
        "name",
        "msg",
        "args",
        "levelname",
        "levelno",
        "pathname",
        "filename",
        "module",
        "exc_info",
        "exc_text",
        "stack_info",
        "lineno",
        "funcName",
        "created",
        "msecs",
        "relativeCreated",
        "thread",
        "threadName",
        "processName",
        "process",
        "message",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key in self._RESERVED_ATTRS or key.startswith("_"):
                continue
            payload[key] = sanitize_log_data(value, key_hint=key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _attach_rotating_file(logger: logging.Logger, path: Path, formatter: logging.Formatter) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for existing in logger.handlers:
        if isinstance(existing, RotatingFileHandler) and Path(existing.baseFilename) == path:
            return
    handler = RotatingFileHandler(
        filename=str(path),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)


def configure_logging() -> tuple[logging.Logger, logging.Logger]:
    """Configure structured app and audit loggers idempotently."""
    settings = get_settings()
    level = getattr(logging, settings.log_level, logging.INFO)
    formatter = JsonLogFormatter()

    app_logger = logging.getLogger("seqvisionx.app")
    app_logger.setLevel(level)
    app_logger.propagate = False
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, RotatingFileHandler) for h in app_logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        app_logger.addHandler(stream_handler)
    _attach_rotating_file(app_logger, settings.log_dir / "app.log", formatter)

    audit_logger = logging.getLogger("seqvisionx.audit")
    audit_logger.setLevel(logging.INFO)
    audit_logger.propagate = False
    _attach_rotating_file(audit_logger, settings.log_dir / "audit.log", formatter)

    return app_logger, audit_logger


def close_logging_handlers() -> None:
    """Flush and close file handlers cleanly (used by test teardown / temp dirs on Windows)."""
    for name in ("seqvisionx.app", "seqvisionx.audit"):
        lgr = logging.getLogger(name)
        for h in list(lgr.handlers):
            if isinstance(h, RotatingFileHandler):
                h.flush()
                h.close()
                lgr.removeHandler(h)

