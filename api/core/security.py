"""Authentication, Argon2id password hashing, rotating refresh tokens, CSRF, and RBAC dependencies."""
from __future__ import annotations

import contextvars
import hashlib
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterator

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response, status
from pydantic import BaseModel

from api.core.config import Settings, get_settings
from api.core.db import get_db, record_audit_event, utc_now_iso

_PASSWORD_HASHER = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=2)
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,63}$")
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class CurrentUser(BaseModel):
    """Authenticated principal resolved from verified JWT."""

    id: str
    email: str
    full_name: str
    role: str
    is_active: bool = True


def normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if len(cleaned) > 254 or not _EMAIL_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Please enter a valid email address.",
        )
    return cleaned


def validate_password_strength(password: str) -> None:
    if len(password) < 8 or len(password) > 128:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Password must be between 8 and 128 characters.",
        )
    if not any(c.islower() for c in password) or not any(c.isupper() for c in password) or not any(c.isdigit() for c in password):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Password must include lowercase, uppercase, and numeric characters.",
        )


def hash_password(password: str) -> str:
    return _PASSWORD_HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError):
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def extract_client_ip(request: Request) -> str:
    settings = get_settings()
    if settings.trusted_proxy_headers:
        forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        if forwarded:
            return forwarded
    return request.client.host if request.client else "unknown"


def create_access_token(user: CurrentUser, settings: Settings | None = None) -> tuple[str, int]:
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    ttl_seconds = cfg.access_token_ttl_minutes * 60
    payload = {
        "sub": user.id,
        "email": user.email,
        "role": user.role,
        "typ": "access",
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(seconds=ttl_seconds)).timestamp()),
    }
    token = jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)
    return token, ttl_seconds


def decode_token(token: str, *, expected_type: str = "access", settings: Settings | None = None) -> dict:
    cfg = settings or get_settings()
    try:
        payload = jwt.decode(
            token,
            cfg.jwt_secret_key,
            algorithms=[cfg.jwt_algorithm],
            options={"require": ["exp", "sub", "jti", "typ"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session token has expired. Please sign in or refresh your session.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if payload.get("typ") != expected_type:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def issue_refresh_token(
    *,
    user_id: str,
    family_id: str | None = None,
    ip_address: str | None = None,
    user_agent: str | None = None,
    settings: Settings | None = None,
    conn=None,
) -> tuple[str, str, str]:
    """Create and persist a rotating refresh token. Returns (raw_token, jti, family_id)."""
    cfg = settings or get_settings()
    now = datetime.now(timezone.utc)
    expires_at = (now + timedelta(days=cfg.refresh_token_ttl_days)).isoformat()
    jti = uuid.uuid4().hex
    fam = family_id or uuid.uuid4().hex
    payload = {
        "sub": user_id,
        "typ": "refresh",
        "jti": jti,
        "fam": fam,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(days=cfg.refresh_token_ttl_days)).timestamp()),
    }
    raw_token = jwt.encode(payload, cfg.jwt_secret_key, algorithm=cfg.jwt_algorithm)
    token_digest = hash_token(raw_token)
    ua = (user_agent or "")[:256]

    def _insert(c) -> None:
        c.execute(
            """
            INSERT INTO refresh_tokens (
                jti, user_id, family_id, token_hash, expires_at, created_at, user_agent, ip_address
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (jti, user_id, fam, token_digest, expires_at, now.isoformat(), ua, ip_address),
        )

    if conn is not None:
        _insert(conn)
    else:
        with get_db(immediate=True) as managed:
            _insert(managed)

    return raw_token, jti, fam


def set_auth_cookies(
    response: Response,
    *,
    access_token: str,
    refresh_token: str,
    settings: Settings | None = None,
) -> str:
    """Attach HttpOnly session cookies plus readable double-submit CSRF cookie."""
    cfg = settings or get_settings()
    csrf_token = secrets.token_urlsafe(32)
    cookie_kwargs = {
        "secure": cfg.cookie_secure,
        "samesite": cfg.cookie_samesite,
        "domain": cfg.cookie_domain,
        "path": "/",
    }
    response.set_cookie(
        key=cfg.access_cookie_name,
        value=access_token,
        max_age=cfg.access_token_ttl_minutes * 60,
        httponly=True,
        **cookie_kwargs,
    )
    response.set_cookie(
        key=cfg.refresh_cookie_name,
        value=refresh_token,
        max_age=cfg.refresh_token_ttl_days * 86400,
        httponly=True,
        **cookie_kwargs,
    )
    response.set_cookie(
        key=cfg.csrf_cookie_name,
        value=csrf_token,
        max_age=cfg.refresh_token_ttl_days * 86400,
        httponly=False,
        **cookie_kwargs,
    )
    return csrf_token


def clear_auth_cookies(response: Response, settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    for cookie_name in (cfg.access_cookie_name, cfg.refresh_cookie_name, cfg.csrf_cookie_name):
        response.delete_cookie(
            key=cookie_name,
            path="/",
            domain=cfg.cookie_domain,
        )


def _enforce_csrf_for_cookie_request(request: Request, cfg: Settings) -> None:
    if request.method.upper() in _SAFE_METHODS:
        return
    csrf_cookie = request.cookies.get(cfg.csrf_cookie_name, "")
    csrf_header = request.headers.get("X-CSRF-Token", "")
    if not csrf_cookie or not csrf_header or not secrets.compare_digest(csrf_cookie, csrf_header):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF validation failed.",
        )


def get_current_user(request: Request) -> CurrentUser:
    """Authenticate caller from Bearer header or HttpOnly access cookie and load active user."""
    cfg = get_settings()
    auth_header = request.headers.get("Authorization", "").strip()
    token: str | None = None
    using_cookie = False

    if auth_header:
        scheme, _, creds = auth_header.partition(" ")
        if scheme.lower() != "bearer" or not creds.strip():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Authorization header format.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = creds.strip()
    else:
        cookie_token = request.cookies.get(cfg.access_cookie_name)
        if cookie_token:
            token = cookie_token
            using_cookie = True

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if using_cookie:
        _enforce_csrf_for_cookie_request(request, cfg)

    payload = decode_token(token, expected_type="access", settings=cfg)
    user_id = str(payload["sub"])

    with get_db() as conn:
        row = conn.execute(
            "SELECT id, email, full_name, role, is_active FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()

    if row is None or not bool(row["is_active"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or disabled.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = CurrentUser(
        id=str(row["id"]),
        email=str(row["email"]),
        full_name=str(row["full_name"]),
        role=str(row["role"]),
        is_active=bool(row["is_active"]),
    )
    request.state.user_id = user.id
    return user


ACTIVE_USER_CONTEXT: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "seqvisionx_active_user_id",
    default=None,
)


def get_active_user_id() -> str | None:
    return ACTIVE_USER_CONTEXT.get()


async def get_authenticated_user(request: Request) -> CurrentUser:
    """Authenticate caller and bind active user ID into request ContextVar for service-layer tenant checks."""
    user = get_current_user(request)
    ACTIVE_USER_CONTEXT.set(user.id)
    return user


def require_roles(*allowed_roles: str) -> Callable[[CurrentUser], CurrentUser]:
    """Dependency factory enforcing RBAC role authorization."""

    def _checker(current_user: CurrentUser = Depends(get_authenticated_user)) -> CurrentUser:
        if current_user.role not in allowed_roles:
            record_audit_event(
                event_type="AUTHZ_DENIED",
                outcome="denied",
                user_id=current_user.id,
                details={"required_roles": list(allowed_roles), "actual_role": current_user.role},
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions for this operation.",
            )
        return current_user

    return _checker
