"""Authentication, session rotation, user profile, preferences, and audit query endpoints."""
from __future__ import annotations

import json
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from api.core.config import get_settings
from api.core.db import get_db, record_audit_event, utc_now_iso
from api.core.rate_limiter import rate_limit_dependency
from api.core.security import (
    CurrentUser,
    clear_auth_cookies,
    create_access_token,
    decode_token,
    extract_client_ip,
    get_authenticated_user,
    hash_password,
    hash_token,
    issue_refresh_token,
    normalize_email,
    require_roles,
    set_auth_cookies,
    validate_password_strength,
    verify_password,
)

router = APIRouter(prefix="/auth", tags=["SeqVisionX Auth"])

_auth_rate_guard = rate_limit_dependency(
    "auth",
    limit_getter=lambda: get_settings().rate_limit_auth_per_min,
)


class RegisterRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=100)


class LoginRequest(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str | None = None


class LogoutRequest(BaseModel):
    refresh_token: str | None = None


class UserPreferencesPayload(BaseModel):
    default_model: str | None = Field(default=None, max_length=64)
    default_platform: str | None = Field(default=None, max_length=32)
    early_stage: str | None = Field(default=None, max_length=16)


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    _rl: None = _auth_rate_guard,
) -> dict[str, Any]:
    cfg = get_settings()
    email = normalize_email(payload.email)
    validate_password_strength(payload.password)
    clean_name = payload.full_name.strip()
    if len(clean_name) < 2:
        raise HTTPException(status_code=422, detail="Full name must be at least 2 characters.")

    user_id = f"usr_{uuid.uuid4().hex[:16]}"
    now = utc_now_iso()
    pw_hash = hash_password(payload.password)
    ip_addr = extract_client_ip(request)
    req_id = getattr(request.state, "request_id", None)
    error_to_raise: HTTPException | None = None

    with get_db(immediate=True) as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing is not None:
            record_audit_event(
                event_type="USER_REGISTER",
                outcome="rejected_duplicate",
                request_id=req_id,
                ip_address=ip_addr,
                resource_type="user",
                details={"email_domain": email.split("@")[-1]},
                conn=conn,
            )
            error_to_raise = HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        else:
            conn.execute(
                """
                INSERT INTO users (id, email, full_name, password_hash, role, is_active, created_at, updated_at, last_login_at)
                VALUES (?, ?, ?, ?, 'analyst', 1, ?, ?, ?)
                """,
                (user_id, email, clean_name, pw_hash, now, now, now),
            )
            conn.execute(
                """
                INSERT INTO user_preferences (user_id, default_model, default_platform, early_stage, updated_at)
                VALUES (?, 'di_stack_oof_lr_83', 'rees46', 'full', ?)
                """,
                (user_id, now),
            )
            user = CurrentUser(id=user_id, email=email, full_name=clean_name, role="analyst", is_active=True)
            access_token, expires_in = create_access_token(user, cfg)
            refresh_token, _jti, _fam = issue_refresh_token(
                user_id=user.id,
                ip_address=ip_addr,
                user_agent=request.headers.get("User-Agent"),
                settings=cfg,
                conn=conn,
            )
            record_audit_event(
                event_type="USER_REGISTER",
                outcome="success",
                user_id=user.id,
                request_id=req_id,
                ip_address=ip_addr,
                resource_type="user",
                resource_id=user.id,
                conn=conn,
            )

    if error_to_raise is not None:
        raise error_to_raise

    csrf_token = set_auth_cookies(response, access_token=access_token, refresh_token=refresh_token, settings=cfg)
    response.headers["Cache-Control"] = "no-store"
    return {
        "user": user.model_dump(),
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "csrf_token": csrf_token,
    }


@router.post("/login")
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    _rl: None = _auth_rate_guard,
) -> dict[str, Any]:
    cfg = get_settings()
    email = normalize_email(payload.email)
    ip_addr = extract_client_ip(request)
    req_id = getattr(request.state, "request_id", None)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    error_to_raise: HTTPException | None = None

    with get_db(immediate=True) as conn:
        row = conn.execute(
            """
            SELECT id, email, full_name, password_hash, role, is_active, failed_login_attempts, locked_until
            FROM users WHERE email = ?
            """,
            (email,),
        ).fetchone()

        if row is None:
            record_audit_event(
                event_type="USER_LOGIN",
                outcome="failed_invalid_credentials",
                request_id=req_id,
                ip_address=ip_addr,
                resource_type="session",
                conn=conn,
            )
            error_to_raise = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
        elif not bool(row["is_active"]):
            record_audit_event(
                event_type="USER_LOGIN",
                outcome="failed_inactive_account",
                user_id=str(row["id"]),
                request_id=req_id,
                ip_address=ip_addr,
                conn=conn,
            )
            error_to_raise = HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled.")
        elif row["locked_until"] and datetime.fromisoformat(str(row["locked_until"])) > now_dt:
            record_audit_event(
                event_type="USER_LOGIN",
                outcome="blocked_account_locked",
                user_id=str(row["id"]),
                request_id=req_id,
                ip_address=ip_addr,
                conn=conn,
            )
            error_to_raise = HTTPException(
                status_code=status.HTTP_423_LOCKED,
                detail="Account temporarily locked due to repeated failed login attempts. Try again later.",
            )
        elif not verify_password(payload.password, str(row["password_hash"])):
            attempts = int(row["failed_login_attempts"] or 0) + 1
            new_lock = None
            if attempts >= cfg.max_failed_login_attempts:
                new_lock = (now_dt + timedelta(minutes=cfg.lockout_minutes)).isoformat()
            conn.execute(
                "UPDATE users SET failed_login_attempts = ?, locked_until = ?, updated_at = ? WHERE id = ?",
                (attempts, new_lock, now_iso, str(row["id"])),
            )
            record_audit_event(
                event_type="USER_LOGIN",
                outcome="failed_invalid_credentials",
                user_id=str(row["id"]),
                request_id=req_id,
                ip_address=ip_addr,
                details={"attempts": attempts, "locked": bool(new_lock)},
                conn=conn,
            )
            error_to_raise = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
        else:
            conn.execute(
                "UPDATE users SET failed_login_attempts = 0, locked_until = NULL, last_login_at = ?, updated_at = ? WHERE id = ?",
                (now_iso, now_iso, str(row["id"])),
            )
            user = CurrentUser(
                id=str(row["id"]),
                email=str(row["email"]),
                full_name=str(row["full_name"]),
                role=str(row["role"]),
                is_active=True,
            )
            access_token, expires_in = create_access_token(user, cfg)
            refresh_token, _jti, _fam = issue_refresh_token(
                user_id=user.id,
                ip_address=ip_addr,
                user_agent=request.headers.get("User-Agent"),
                settings=cfg,
                conn=conn,
            )
            record_audit_event(
                event_type="USER_LOGIN",
                outcome="success",
                user_id=user.id,
                request_id=req_id,
                ip_address=ip_addr,
                resource_type="session",
                conn=conn,
            )

    if error_to_raise is not None:
        raise error_to_raise

    csrf_token = set_auth_cookies(response, access_token=access_token, refresh_token=refresh_token, settings=cfg)
    response.headers["Cache-Control"] = "no-store"
    return {
        "user": user.model_dump(),
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "csrf_token": csrf_token,
    }


@router.post("/refresh")
def refresh_session(
    request: Request,
    response: Response,
    payload: RefreshRequest | None = Body(default=None),
    _rl: None = _auth_rate_guard,
) -> dict[str, Any]:
    cfg = get_settings()
    body_token = payload.refresh_token if payload and payload.refresh_token else None
    cookie_token = request.cookies.get(cfg.refresh_cookie_name)
    raw_refresh = body_token or cookie_token
    if not raw_refresh:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token missing.")

    if not body_token and cookie_token:
        csrf_cookie = request.cookies.get(cfg.csrf_cookie_name, "")
        csrf_header = request.headers.get("X-CSRF-Token", "")
        if csrf_cookie and (not csrf_header or not secrets.compare_digest(csrf_cookie, csrf_header)):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="CSRF validation failed.")

    claims = decode_token(raw_refresh, expected_type="refresh", settings=cfg)
    jti = str(claims["jti"])
    user_id = str(claims["sub"])
    token_digest = hash_token(raw_refresh)
    ip_addr = extract_client_ip(request)
    req_id = getattr(request.state, "request_id", None)
    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    error_to_raise: HTTPException | None = None

    with get_db(immediate=True) as conn:
        rt = conn.execute(
            "SELECT jti, user_id, family_id, expires_at, revoked_at FROM refresh_tokens WHERE jti = ? AND token_hash = ?",
            (jti, token_digest),
        ).fetchone()
        if rt is None:
            error_to_raise = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token.")
        elif rt["revoked_at"] is not None:
            # Refresh token replay attack -> revoke entire family cleanly and COMMIT before raising!
            conn.execute(
                "UPDATE refresh_tokens SET revoked_at = COALESCE(revoked_at, ?) WHERE family_id = ?",
                (now_iso, str(rt["family_id"])),
            )
            record_audit_event(
                event_type="TOKEN_REUSE_DETECTED",
                outcome="revoked_family",
                user_id=user_id,
                request_id=req_id,
                ip_address=ip_addr,
                resource_type="refresh_family",
                resource_id=str(rt["family_id"]),
                conn=conn,
            )
            error_to_raise = HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh token reuse detected. Session family revoked.",
            )
        elif datetime.fromisoformat(str(rt["expires_at"])) <= now_dt:
            error_to_raise = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token expired.")
        else:
            user_row = conn.execute(
                "SELECT id, email, full_name, role, is_active FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            if user_row is None or not bool(user_row["is_active"]):
                error_to_raise = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account disabled.")
            else:
                user = CurrentUser(
                    id=str(user_row["id"]),
                    email=str(user_row["email"]),
                    full_name=str(user_row["full_name"]),
                    role=str(user_row["role"]),
                    is_active=True,
                )
                new_refresh, new_jti, _fam = issue_refresh_token(
                    user_id=user.id,
                    family_id=str(rt["family_id"]),
                    ip_address=ip_addr,
                    user_agent=request.headers.get("User-Agent"),
                    settings=cfg,
                    conn=conn,
                )
                conn.execute(
                    "UPDATE refresh_tokens SET revoked_at = ?, replaced_by_jti = ? WHERE jti = ?",
                    (now_iso, new_jti, jti),
                )
                access_token, expires_in = create_access_token(user, cfg)
                record_audit_event(
                    event_type="TOKEN_REFRESH",
                    outcome="success",
                    user_id=user.id,
                    request_id=req_id,
                    ip_address=ip_addr,
                    conn=conn,
                )

    if error_to_raise is not None:
        raise error_to_raise

    csrf_token = set_auth_cookies(response, access_token=access_token, refresh_token=new_refresh, settings=cfg)
    response.headers["Cache-Control"] = "no-store"
    return {
        "user": user.model_dump(),
        "access_token": access_token,
        "refresh_token": new_refresh,
        "token_type": "bearer",
        "expires_in": expires_in,
        "csrf_token": csrf_token,
    }


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    payload: LogoutRequest | None = Body(default=None),
) -> dict[str, Any]:
    cfg = get_settings()
    raw_refresh = (payload.refresh_token if payload and payload.refresh_token else None) or request.cookies.get(
        cfg.refresh_cookie_name
    )
    now_iso = utc_now_iso()
    user_id: str | None = None

    if raw_refresh:
        try:
            claims = decode_token(raw_refresh, expected_type="refresh", settings=cfg)
            user_id = str(claims["sub"])
            fam = str(claims.get("fam") or "")
            with get_db(immediate=True) as conn:
                if fam:
                    conn.execute(
                        "UPDATE refresh_tokens SET revoked_at = COALESCE(revoked_at, ?) WHERE family_id = ?",
                        (now_iso, fam),
                    )
                else:
                    conn.execute(
                        "UPDATE refresh_tokens SET revoked_at = COALESCE(revoked_at, ?) WHERE token_hash = ?",
                        (now_iso, hash_token(raw_refresh)),
                    )
        except HTTPException:
            pass

    clear_auth_cookies(response, cfg)
    record_audit_event(
        event_type="USER_LOGOUT",
        outcome="success",
        user_id=user_id,
        request_id=getattr(request.state, "request_id", None),
        ip_address=extract_client_ip(request),
    )
    response.headers["Cache-Control"] = "no-store"
    return {"logged_out": True}


@router.get("/me")
def get_me(current_user: CurrentUser = Depends(get_authenticated_user), response: Response = None) -> dict[str, Any]:
    with get_db() as conn:
        pref = conn.execute(
            "SELECT default_model, default_platform, early_stage, updated_at FROM user_preferences WHERE user_id = ?",
            (current_user.id,),
        ).fetchone()
    if response is not None:
        response.headers["Cache-Control"] = "no-store"
    return {
        "user": current_user.model_dump(),
        "preferences": dict(pref) if pref else {
            "default_model": "di_stack_oof_lr_83",
            "default_platform": "rees46",
            "early_stage": "full",
        },
    }


@router.put("/preferences")
def update_preferences(
    payload: UserPreferencesPayload,
    current_user: CurrentUser = Depends(get_authenticated_user),
) -> dict[str, Any]:
    now = utc_now_iso()
    with get_db(immediate=True) as conn:
        conn.execute(
            """
            INSERT INTO user_preferences (user_id, default_model, default_platform, early_stage, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                default_model = COALESCE(excluded.default_model, user_preferences.default_model),
                default_platform = COALESCE(excluded.default_platform, user_preferences.default_platform),
                early_stage = COALESCE(excluded.early_stage, user_preferences.early_stage),
                updated_at = excluded.updated_at
            """,
            (current_user.id, payload.default_model, payload.default_platform, payload.early_stage, now),
        )
        pref = conn.execute(
            "SELECT default_model, default_platform, early_stage, updated_at FROM user_preferences WHERE user_id = ?",
            (current_user.id,),
        ).fetchone()
    return {"preferences": dict(pref) if pref else {}}


@router.get("/audit-events")
def list_audit_events(
    limit: int = 50,
    current_user: CurrentUser = Depends(get_authenticated_user),
) -> dict[str, Any]:
    bounded_limit = max(1, min(limit, 200))
    with get_db() as conn:
        if current_user.role == "admin":
            rows = conn.execute(
                "SELECT id, event_type, user_id, request_id, ip_address, resource_type, resource_id, outcome, detail_json, created_at "
                "FROM audit_events ORDER BY id DESC LIMIT ?",
                (bounded_limit,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, event_type, user_id, request_id, ip_address, resource_type, resource_id, outcome, detail_json, created_at "
                "FROM audit_events WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (current_user.id, bounded_limit),
            ).fetchall()
    events = []
    for r in rows:
        item = dict(r)
        if item.get("detail_json"):
            item["details"] = json.loads(item.pop("detail_json"))
        else:
            item.pop("detail_json", None)
            item["details"] = {}
        events.append(item)
    return {"events": events, "count": len(events)}


@router.get("/admin/overview")
def admin_overview(admin_user: CurrentUser = Depends(require_roles("admin"))) -> dict[str, Any]:
    """Admin-only operational stats demonstrating RBAC separation."""
    with get_db() as conn:
        users_count = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
        datasets_count = conn.execute("SELECT COUNT(*) AS c FROM datasets WHERE deleted_at IS NULL").fetchone()["c"]
        preds_count = conn.execute("SELECT COUNT(*) AS c FROM predictions_meta").fetchone()["c"]
    return {
        "admin_user_id": admin_user.id,
        "users_count": int(users_count),
        "active_datasets_count": int(datasets_count),
        "predictions_logged": int(preds_count),
    }
