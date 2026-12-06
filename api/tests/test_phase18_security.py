"""Phase 18 Comprehensive Production Security, Data Isolation, Auth & Operational Hardening Tests."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.core.config import ConfigurationError, build_settings_from_env, get_settings, reset_settings_cache
from api.core.db import get_db, run_migrations
from api.core.logging_config import close_logging_handlers
from api.core.rate_limiter import reset_rate_limits
from api.main import app
from api.services.seqvisionx.dataset_service import cleanup_expired_datasets
from scripts.backup_restore import create_backup, restore_backup, verify_backup


VALID_CSV = (
    "event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session\n"
    "2019-11-05 10:00:00 UTC,view,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
    "2019-11-05 10:01:00 UTC,view,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
    "2019-11-05 10:02:00 UTC,cart,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
    "2019-11-05 10:03:00 UTC,purchase,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
    "2019-11-05 11:00:00 UTC,view,2001,20,apparel.shoes,nike,120.0,88,s_beta\n"
    "2019-11-05 11:01:00 UTC,cart,2001,20,apparel.shoes,nike,120.0,88,s_beta\n"
).encode("utf-8")


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_root = tmp_path / "storage"
    db_path = storage_root / "db" / "seqvisionx.sqlite3"
    log_dir = tmp_path / "logs"
    backup_dir = tmp_path / "backups"

    monkeypatch.setenv("SEQVISIONX_DISABLE_DOTENV", "1")
    monkeypatch.setenv("SEQVISIONX_ENV", "testing")
    monkeypatch.setenv("SEQVISIONX_JWT_SECRET_KEY", "unit-test-very-strong-signing-secret-key-at-least-32-chars")
    monkeypatch.setenv("SEQVISIONX_STORAGE_ROOT", str(storage_root))
    monkeypatch.setenv("SEQVISIONX_DB_PATH", str(db_path))
    monkeypatch.setenv("SEQVISIONX_LOG_DIR", str(log_dir))
    monkeypatch.setenv("SEQVISIONX_BACKUP_DIR", str(backup_dir))
    monkeypatch.setenv("SEQVISIONX_RATE_LIMIT_AUTH_PER_MIN", "30")
    monkeypatch.setenv("SEQVISIONX_RATE_LIMIT_UPLOAD_PER_MIN", "20")
    monkeypatch.setenv("SEQVISIONX_RATE_LIMIT_HEAVY_PER_MIN", "40")
    monkeypatch.setenv("SEQVISIONX_MAX_FAILED_LOGIN_ATTEMPTS", "5")
    reset_settings_cache()
    run_migrations(db_path)
    reset_rate_limits()
    try:
        with TestClient(app) as client:
            yield client, storage_root, db_path, log_dir, backup_dir
    finally:
        close_logging_handlers()
        reset_settings_cache()


def _register_and_headers(client: TestClient, email: str, full_name: str, password: str = "StrongPass123!") -> tuple[dict, str, dict[str, str]]:
    r = client.post("/api/v1/seqvisionx/auth/register", json={"email": email, "password": password, "full_name": full_name})
    assert r.status_code == 201, r.text
    body = r.json()
    return body["user"], body["refresh_token"], {"Authorization": f"Bearer {body['access_token']}"}


def test_1_unauthenticated_and_invalid_tokens_rejected(isolated_env) -> None:
    client, *_ = isolated_env

    # Public liveness and readiness allowed
    assert client.get("/api/v1/seqvisionx/health").status_code == 200
    ready = client.get("/api/v1/seqvisionx/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    # Protected endpoints fail 401 when unauthenticated
    protected_calls = [
        ("GET", "/api/v1/seqvisionx/auth/me"),
        ("GET", "/api/v1/seqvisionx/datasets"),
        ("POST", "/api/v1/seqvisionx/datasets/upload"),
        ("GET", "/api/v1/seqvisionx/datasets/ds16_1234567890ab"),
        ("GET", "/api/v1/seqvisionx/datasets/ds16_1234567890ab/profile"),
        ("POST", "/api/v1/seqvisionx/datasets/ds16_1234567890ab/detect-schema"),
        ("POST", "/api/v1/seqvisionx/datasets/ds16_1234567890ab/prepare"),
        ("POST", "/api/v1/seqvisionx/predict"),
        ("POST", "/api/v1/seqvisionx/predict/early"),
        ("POST", "/api/v1/seqvisionx/explain"),
        ("GET", "/api/v1/seqvisionx/models"),
        ("POST", "/api/v1/seqvisionx/models/compare"),
        ("GET", "/api/v1/seqvisionx/monitoring/rees46"),
        ("POST", "/api/v1/seqvisionx/monitoring/rees46/evaluate"),
    ]
    for method, path in protected_calls:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Cache-Control") == "no-store"

    # Tampered & expired JWTs rejected
    assert client.get("/api/v1/seqvisionx/auth/me", headers={"Authorization": "Bearer not.a.jwt"}).status_code == 401

    cfg = get_settings()
    expired_tok = jwt.encode(
        {
            "sub": "usr_fake",
            "typ": "access",
            "jti": "jti_exp",
            "exp": int((datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()),
        },
        cfg.jwt_secret_key,
        algorithm="HS256",
    )
    assert client.get("/api/v1/seqvisionx/auth/me", headers={"Authorization": f"Bearer {expired_tok}"}).status_code == 401


def test_2_multi_user_data_isolation_and_storage_hierarchy(isolated_env) -> None:
    client, storage_root, *_ = isolated_env

    user_a, _rt_a, hdr_a = _register_and_headers(client, "usera@seqvisionx.local", "User Alpha")
    user_b, _rt_b, hdr_b = _register_and_headers(client, "userb@seqvisionx.local", "User Beta")

    # User A uploads dataset
    up_a = client.post(
        "/api/v1/seqvisionx/datasets/upload",
        headers=hdr_a,
        files={"file": ("tenant_a.csv", io.BytesIO(VALID_CSV), "text/csv")},
    )
    assert up_a.status_code == 200, up_a.text
    ds_a = up_a.json()["dataset_id"]

    # Physical directory lives strictly under storage/users/{user_a['id']}/datasets/{ds_a}/
    user_a_dir = storage_root / "users" / user_a["id"] / "datasets" / ds_a
    assert (user_a_dir / "original" / "tenant_a.csv").is_file()
    assert (user_a_dir / "metadata" / "meta.json").is_file()

    # User A prepares dataset & runs monitoring evaluation on custom merchant ID
    assert client.post(f"/api/v1/seqvisionx/datasets/{ds_a}/prepare", headers=hdr_a, json={}).status_code == 200
    mon_a = client.post(
        "/api/v1/seqvisionx/monitoring/custom_merchant_x/evaluate",
        headers=hdr_a,
        json={"dataset_id": ds_a, "model_id": "joint_stack_oof_lr_83"},
    )
    assert mon_a.status_code == 200

    # User B listing datasets sees 0 of User A's datasets
    list_b = client.get("/api/v1/seqvisionx/datasets", headers=hdr_b).json()
    assert list_b["count"] == 0

    # User B uploading the exact same bytes MUST NOT see User A's duplicate SHA ID!
    up_b_same = client.post(
        "/api/v1/seqvisionx/datasets/upload",
        headers=hdr_b,
        files={"file": ("tenant_b_same.csv", io.BytesIO(VALID_CSV), "text/csv")},
    )
    assert up_b_same.status_code == 200
    assert up_b_same.json()["duplicate_upload_detected"] is False
    assert up_b_same.json()["upload_status"] == "uploaded"
    assert ds_a not in up_b_same.text

    # User B accessing any endpoint targeting User A's ds_a must fail cleanly with 404 without leaking details
    cross_tenant_calls = [
        ("GET", f"/api/v1/seqvisionx/datasets/{ds_a}"),
        ("GET", f"/api/v1/seqvisionx/datasets/{ds_a}/status"),
        ("GET", f"/api/v1/seqvisionx/datasets/{ds_a}/preview"),
        ("GET", f"/api/v1/seqvisionx/datasets/{ds_a}/sessions"),
        ("GET", f"/api/v1/seqvisionx/datasets/{ds_a}/profile"),
        ("POST", f"/api/v1/seqvisionx/datasets/{ds_a}/detect-schema"),
        ("POST", f"/api/v1/seqvisionx/datasets/{ds_a}/prepare"),
        ("DELETE", f"/api/v1/seqvisionx/datasets/{ds_a}"),
    ]
    for method, url in cross_tenant_calls:
        r = client.request(method, url, headers=hdr_b)
        assert r.status_code == 404, f"Cross-tenant {method} {url} leaked status={r.status_code}"
        assert "tenant_a.csv" not in r.text

    r_pred_b = client.post("/api/v1/seqvisionx/predict", headers=hdr_b, json={"dataset_id": ds_a})
    assert r_pred_b.status_code == 404
    r_exp_b = client.post("/api/v1/seqvisionx/explain", headers=hdr_b, json={"dataset_id": ds_a})
    assert r_exp_b.status_code == 404
    r_cmp_b = client.post("/api/v1/seqvisionx/models/compare", headers=hdr_b, json={"dataset_id": ds_a, "model_ids": ["di_lgbm_83", "joint_stack_oof_lr_83"]})
    assert r_cmp_b.status_code == 404
    r_mon_b = client.post("/api/v1/seqvisionx/monitoring/custom_merchant_x/evaluate", headers=hdr_b, json={"dataset_id": ds_a})
    assert r_mon_b.status_code == 404

    # User A still owns and can delete cleanly
    assert client.delete(f"/api/v1/seqvisionx/datasets/{ds_a}", headers=hdr_a).status_code == 200
    assert not user_a_dir.exists()


def test_3_auth_rotation_replay_detection_lockout_rbac_and_csrf(isolated_env) -> None:
    client, *_ = isolated_env
    user, refresh_1, hdr_user = _register_and_headers(client, "analyst1@seqvisionx.local", "Analyst One")

    # RBAC: analyst denied on admin endpoint, admin allowed
    assert client.get("/api/v1/seqvisionx/auth/admin/overview", headers=hdr_user).status_code == 403
    with get_db(immediate=True) as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE id = ?", (user["id"],))
    assert client.get("/api/v1/seqvisionx/auth/admin/overview", headers=hdr_user).status_code == 200

    # Refresh token rotation
    r_ref = client.post("/api/v1/seqvisionx/auth/refresh", json={"refresh_token": refresh_1})
    assert r_ref.status_code == 200
    refresh_2 = r_ref.json()["refresh_token"]
    assert refresh_2 != refresh_1

    # Replay of revoked refresh_1 revokes whole family including refresh_2!
    r_replay = client.post("/api/v1/seqvisionx/auth/refresh", json={"refresh_token": refresh_1})
    assert r_replay.status_code == 401
    assert "revoked" in r_replay.json()["detail"].lower()
    assert client.post("/api/v1/seqvisionx/auth/refresh", json={"refresh_token": refresh_2}).status_code == 401

    # Cookie-based CSRF double-submit enforcement
    r_login = client.post("/api/v1/seqvisionx/auth/login", json={"email": "analyst1@seqvisionx.local", "password": "StrongPass123!"})
    assert r_login.status_code == 200
    csrf_val = client.cookies.get("seqvisionx_csrf")
    assert csrf_val
    # Missing CSRF on cookie-authenticated POST fails 403
    assert client.post("/api/v1/seqvisionx/predict", json={"events": []}).status_code == 403
    # With matching X-CSRF-Token passes CSRF check (fails 400/422 payload validation, not 403)
    assert client.post("/api/v1/seqvisionx/predict", json={"events": []}, headers={"X-CSRF-Token": csrf_val}).status_code != 403

    # Clear cookies, test failed login lockout after 5 bad attempts
    client.cookies.clear()
    _register_and_headers(client, "locktarget@seqvisionx.local", "Lock Target")
    for _ in range(5):
        bad = client.post("/api/v1/seqvisionx/auth/login", json={"email": "locktarget@seqvisionx.local", "password": "WrongPassword99!"})
        assert bad.status_code == 401
    locked = client.post("/api/v1/seqvisionx/auth/login", json={"email": "locktarget@seqvisionx.local", "password": "StrongPass123!"})
    assert locked.status_code == 423


def test_4_upload_security_rate_limits_bounds_logging_and_backup(isolated_env) -> None:
    client, storage_root, db_path, log_dir, backup_dir = isolated_env
    user, _rt, hdr = _register_and_headers(client, "secops@seqvisionx.local", "Sec Ops", password="VerySecretPassword9!")

    # Malicious upload attempts
    assert client.post("/api/v1/seqvisionx/datasets/upload", headers=hdr, files={"file": ("payload.html", io.BytesIO(b"<script>alert(1)</script>"), "text/html")}).status_code == 400
    assert client.post("/api/v1/seqvisionx/datasets/upload", headers=hdr, files={"file": ("..\\..\\evil.csv", io.BytesIO(VALID_CSV), "text/csv")}).status_code == 400
    assert client.post("/api/v1/seqvisionx/datasets/upload", headers=hdr, files={"file": ("fake.parquet", io.BytesIO(b"PAR1_BROKEN_FOOTER"), "application/octet-stream")}).status_code == 400
    assert client.post("/api/v1/seqvisionx/datasets/upload", headers=hdr, files={"file": ("empty.csv", io.BytesIO(b""), "text/csv")}).status_code == 400

    # Valid Parquet upload + verify backup/restore roundtrip
    df_ok = pd.DataFrame({"event_time": ["2019-11-05 10:00:00 UTC"], "event_type": ["view"], "product_id": [42]})
    buf = io.BytesIO()
    df_ok.to_parquet(buf, index=False)
    up_ok = client.post("/api/v1/seqvisionx/datasets/upload", headers=hdr, files={"file": ("clean.parquet", io.BytesIO(buf.getvalue()), "application/octet-stream")})
    assert up_ok.status_code == 200
    ds_id = up_ok.json()["dataset_id"]

    # Bounded explain parameters enforced
    assert client.post("/api/v1/seqvisionx/explain", headers=hdr, json={"top_k": 500}).status_code == 422

    # Structured log redaction: secrets/passwords must NEVER appear in logs
    app_log = (log_dir / "app.log").read_text(encoding="utf-8") if (log_dir / "app.log").exists() else ""
    audit_log = (log_dir / "audit.log").read_text(encoding="utf-8") if (log_dir / "audit.log").exists() else ""
    assert "VerySecretPassword9!" not in app_log
    assert "VerySecretPassword9!" not in audit_log

    # Backup + verify + tamper detection + restore
    bak = create_backup(backup_dir)
    snap_dir = Path(bak["snapshot_dir"])
    assert verify_backup(snap_dir)["verified"] is True

    # Simulate deleting dataset file, then restoring from verified snapshot
    client.delete(f"/api/v1/seqvisionx/datasets/{ds_id}", headers=hdr)
    assert client.get(f"/api/v1/seqvisionx/datasets/{ds_id}", headers=hdr).status_code == 404
    restored = restore_backup(snap_dir, target_db=db_path, target_storage_root=storage_root)
    assert restored["restored"] is True
    assert client.get(f"/api/v1/seqvisionx/datasets/{ds_id}", headers=hdr).status_code == 200

    # Rate limit triggers 429 + Retry-After
    reset_rate_limits()
    statuses = []
    for _ in range(32):
        r = client.post("/api/v1/seqvisionx/auth/login", json={"email": "nobody@seqvisionx.local", "password": "BadPassword123"})
        statuses.append(r.status_code)
        if r.status_code == 429:
            assert int(r.headers["Retry-After"]) >= 1
            break
    assert 429 in statuses

    # Expired upload cleanup test
    with get_db(immediate=True) as conn:
        conn.execute("UPDATE datasets SET expires_at = ? WHERE dataset_id = ?", ("2000-01-01T00:00:00+00:00", ds_id))
    assert cleanup_expired_datasets() >= 1
    assert client.get(f"/api/v1/seqvisionx/datasets/{ds_id}", headers=hdr).status_code == 404


def test_5_environment_fail_fast_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEQVISIONX_DISABLE_DOTENV", "1")
    monkeypatch.setenv("SEQVISIONX_ENV", "production")
    monkeypatch.setenv("SEQVISIONX_JWT_SECRET_KEY", "changeme")
    monkeypatch.setenv("SEQVISIONX_CORS_ORIGINS", "https://app.seqvisionx.example.com")
    monkeypatch.setenv("SEQVISIONX_COOKIE_SECURE", "true")
    with pytest.raises(ConfigurationError):
        build_settings_from_env()

    monkeypatch.setenv("SEQVISIONX_JWT_SECRET_KEY", "a-very-long-random-production-secret-key-with-entropy-0123456789")
    monkeypatch.setenv("SEQVISIONX_CORS_ORIGINS", "*")
    with pytest.raises(ConfigurationError):
        build_settings_from_env()

    monkeypatch.setenv("SEQVISIONX_CORS_ORIGINS", "https://app.seqvisionx.example.com")
    monkeypatch.setenv("SEQVISIONX_COOKIE_SECURE", "false")
    with pytest.raises(ConfigurationError):
        build_settings_from_env()

    monkeypatch.setenv("SEQVISIONX_COOKIE_SECURE", "true")
    monkeypatch.setenv("SEQVISIONX_DEV_AUTO_AUTH", "true")
    with pytest.raises(ConfigurationError):
        build_settings_from_env()

    monkeypatch.setenv("SEQVISIONX_DEV_AUTO_AUTH", "false")
    prod_cfg = build_settings_from_env()
    assert prod_cfg.is_production and prod_cfg.expose_docs is False
