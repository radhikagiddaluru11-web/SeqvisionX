"""Centralised environment configuration and fail-fast startup validation for SeqVisionX."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_ENVS = ("development", "testing", "staging", "production")
_WEAK_SECRET_MARKERS = {
    "",
    "secret",
    "changeme",
    "change-me",
    "change_me",
    "replace-me",
    "your-secret-key",
    "supersecret",
    "dev-secret",
    "test-secret",
    "seqvisionx-secret",
    "dev-only-insecure-local-key-not-for-production-use-0000",
}
_DEV_FALLBACK_SECRET = "dev-only-insecure-local-key-not-for-production-use-0000"


class ConfigurationError(RuntimeError):
    """Raised when environment configuration violates security or deployment invariants."""


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"Invalid boolean setting value: {raw!r}")


def _parse_int(raw: str | None, default: int, *, minimum: int = 1) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Invalid integer setting value: {raw!r}") from exc
    if parsed < minimum:
        raise ConfigurationError(f"Setting value {parsed} must be >= {minimum}")
    return parsed


def load_env_file_if_present(env_path: Path | None = None) -> None:
    """Populate unset environment variables from api/.env in non-container local runs."""
    if os.environ.get("SEQVISIONX_DISABLE_DOTENV", "").strip().lower() in {"1", "true", "yes"}:
        return
    candidate = env_path or (PROJECT_ROOT / "api" / ".env")
    if not candidate.is_file():
        return
    for line in candidate.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class Settings(BaseModel):
    """Validated runtime settings across development, testing, staging, and production."""

    env: Literal["development", "testing", "staging", "production"] = "development"
    jwt_secret_key: str = Field(..., min_length=16)
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = 15
    refresh_token_ttl_days: int = 7

    cookie_secure: bool = False
    cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    cookie_domain: str | None = None
    access_cookie_name: str = "seqvisionx_access"
    refresh_cookie_name: str = "seqvisionx_refresh"
    csrf_cookie_name: str = "seqvisionx_csrf"

    cors_origins: list[str] = Field(default_factory=list)

    storage_root: Path
    database_path: Path
    log_dir: Path
    backup_dir: Path

    max_upload_mb: int = 100
    max_json_body_bytes: int = 2 * 1024 * 1024
    max_concurrent_heavy_jobs: int = 2
    max_predict_rows: int = 5000
    max_explain_rows: int = 25
    min_free_disk_mb: int = 256
    temp_file_ttl_hours: int = 24
    max_failed_login_attempts: int = 5
    lockout_minutes: int = 15

    rate_limit_auth_per_min: int = 20
    rate_limit_upload_per_min: int = 12
    rate_limit_heavy_per_min: int = 30
    rate_limit_general_per_min: int = 240

    log_level: str = "INFO"
    dev_auto_auth: bool = False
    expose_docs: bool = True
    trusted_proxy_headers: bool = False
    allow_insecure_staging_http: bool = False
    enable_hsts: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    @property
    def is_staging_or_prod(self) -> bool:
        return self.env in {"staging", "production"}


def build_settings_from_env() -> Settings:
    """Construct and validate settings from current environment variables."""
    load_env_file_if_present()

    raw_env = os.environ.get("SEQVISIONX_ENV", "development").strip().lower()
    if raw_env not in VALID_ENVS:
        raise ConfigurationError(
            f"Unsupported SEQVISIONX_ENV={raw_env!r}; expected one of {VALID_ENVS}"
        )

    raw_secret = os.environ.get("SEQVISIONX_JWT_SECRET_KEY", "").strip()
    if not raw_secret:
        if raw_env in {"development", "testing"}:
            raw_secret = _DEV_FALLBACK_SECRET
        else:
            raise ConfigurationError(
                f"SEQVISIONX_JWT_SECRET_KEY is required in {raw_env} environment"
            )

    if raw_env in {"staging", "production"}:
        if len(raw_secret) < 32 or raw_secret.lower() in _WEAK_SECRET_MARKERS or len(set(raw_secret)) < 10:
            raise ConfigurationError(
                "SEQVISIONX_JWT_SECRET_KEY is too weak or uses a placeholder/dev value for staging/production"
            )

    raw_cors = os.environ.get("SEQVISIONX_CORS_ORIGINS", "").strip()
    if raw_cors:
        cors_origins = [origin.strip() for origin in raw_cors.split(",") if origin.strip()]
    elif raw_env in {"development", "testing"}:
        cors_origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8080",
            "http://127.0.0.1:8080",
        ]
    else:
        raise ConfigurationError(
            f"SEQVISIONX_CORS_ORIGINS must be explicitly configured in {raw_env}"
        )

    if "*" in cors_origins:
        raise ConfigurationError("Wildcard '*' is forbidden in SEQVISIONX_CORS_ORIGINS")
    if raw_env == "production":
        for origin in cors_origins:
            if "localhost" in origin or "127.0.0.1" in origin or origin.startswith("http://"):
                raise ConfigurationError(
                    f"Production CORS origin must use HTTPS and non-localhost host, got: {origin!r}"
                )

    dev_auto_auth = _parse_bool(os.environ.get("SEQVISIONX_DEV_AUTO_AUTH"), False)
    if dev_auto_auth and raw_env != "development":
        raise ConfigurationError("SEQVISIONX_DEV_AUTO_AUTH=true is only permitted in development")

    default_cookie_secure = raw_env in {"staging", "production"}
    cookie_secure = _parse_bool(os.environ.get("SEQVISIONX_COOKIE_SECURE"), default_cookie_secure)
    allow_insecure_staging_http = _parse_bool(
        os.environ.get("SEQVISIONX_ALLOW_INSECURE_STAGING_HTTP"), False
    )

    if raw_env == "production" and not cookie_secure:
        raise ConfigurationError("SEQVISIONX_COOKIE_SECURE must be true in production")
    if raw_env == "staging" and not cookie_secure and not allow_insecure_staging_http:
        raise ConfigurationError(
            "SEQVISIONX_COOKIE_SECURE must be true in staging unless SEQVISIONX_ALLOW_INSECURE_STAGING_HTTP=true"
        )

    raw_samesite = os.environ.get("SEQVISIONX_COOKIE_SAMESITE", "lax").strip().lower()
    if raw_samesite not in {"lax", "strict", "none"}:
        raise ConfigurationError(f"Invalid SEQVISIONX_COOKIE_SAMESITE={raw_samesite!r}")
    if raw_samesite == "none" and not cookie_secure:
        raise ConfigurationError("SameSite=None requires SEQVISIONX_COOKIE_SECURE=true")

    storage_root = Path(os.environ.get("SEQVISIONX_STORAGE_ROOT", str(PROJECT_ROOT / "storage"))).resolve()
    database_path = Path(
        os.environ.get("SEQVISIONX_DB_PATH", str(storage_root / "db" / "seqvisionx.sqlite3"))
    ).resolve()
    log_dir = Path(os.environ.get("SEQVISIONX_LOG_DIR", str(PROJECT_ROOT / "logs"))).resolve()
    backup_dir = Path(os.environ.get("SEQVISIONX_BACKUP_DIR", str(PROJECT_ROOT / "backups"))).resolve()

    default_docs = raw_env != "production"
    expose_docs = _parse_bool(os.environ.get("SEQVISIONX_EXPOSE_DOCS"), default_docs)

    return Settings(
        env=raw_env,  # type: ignore[arg-type]
        jwt_secret_key=raw_secret,
        jwt_algorithm="HS256",
        access_token_ttl_minutes=_parse_int(os.environ.get("SEQVISIONX_ACCESS_TOKEN_TTL_MINUTES"), 15, minimum=1),
        refresh_token_ttl_days=_parse_int(os.environ.get("SEQVISIONX_REFRESH_TOKEN_TTL_DAYS"), 7, minimum=1),
        cookie_secure=cookie_secure,
        cookie_samesite=raw_samesite,  # type: ignore[arg-type]
        cookie_domain=os.environ.get("SEQVISIONX_COOKIE_DOMAIN") or None,
        cors_origins=cors_origins,
        storage_root=storage_root,
        database_path=database_path,
        log_dir=log_dir,
        backup_dir=backup_dir,
        max_upload_mb=_parse_int(os.environ.get("SEQVISIONX_MAX_UPLOAD_MB"), 100, minimum=1),
        max_json_body_bytes=_parse_int(os.environ.get("SEQVISIONX_MAX_JSON_BODY_BYTES"), 2 * 1024 * 1024, minimum=1024),
        max_concurrent_heavy_jobs=_parse_int(os.environ.get("SEQVISIONX_MAX_CONCURRENT_HEAVY_JOBS"), 2, minimum=1),
        max_predict_rows=_parse_int(os.environ.get("SEQVISIONX_MAX_PREDICT_ROWS"), 5000, minimum=1),
        max_explain_rows=_parse_int(os.environ.get("SEQVISIONX_MAX_EXPLAIN_ROWS"), 25, minimum=1),
        min_free_disk_mb=_parse_int(os.environ.get("SEQVISIONX_MIN_FREE_DISK_MB"), 256, minimum=0),
        temp_file_ttl_hours=_parse_int(os.environ.get("SEQVISIONX_TEMP_FILE_TTL_HOURS"), 24, minimum=1),
        max_failed_login_attempts=_parse_int(os.environ.get("SEQVISIONX_MAX_FAILED_LOGIN_ATTEMPTS"), 5, minimum=1),
        lockout_minutes=_parse_int(os.environ.get("SEQVISIONX_LOCKOUT_MINUTES"), 15, minimum=1),
        rate_limit_auth_per_min=_parse_int(os.environ.get("SEQVISIONX_RATE_LIMIT_AUTH_PER_MIN"), 20, minimum=1),
        rate_limit_upload_per_min=_parse_int(os.environ.get("SEQVISIONX_RATE_LIMIT_UPLOAD_PER_MIN"), 12, minimum=1),
        rate_limit_heavy_per_min=_parse_int(os.environ.get("SEQVISIONX_RATE_LIMIT_HEAVY_PER_MIN"), 30, minimum=1),
        rate_limit_general_per_min=_parse_int(os.environ.get("SEQVISIONX_RATE_LIMIT_GENERAL_PER_MIN"), 240, minimum=1),
        log_level=os.environ.get("SEQVISIONX_LOG_LEVEL", "INFO").strip().upper(),
        dev_auto_auth=dev_auto_auth,
        expose_docs=expose_docs,
        trusted_proxy_headers=_parse_bool(os.environ.get("SEQVISIONX_TRUSTED_PROXY_HEADERS"), False),
        allow_insecure_staging_http=allow_insecure_staging_http,
        enable_hsts=_parse_bool(os.environ.get("SEQVISIONX_ENABLE_HSTS"), raw_env == "production"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached validated Settings; call reset_settings_cache() after env changes in tests."""
    return build_settings_from_env()


def reset_settings_cache() -> None:
    """Clear settings cache for isolated tests."""
    get_settings.cache_clear()
