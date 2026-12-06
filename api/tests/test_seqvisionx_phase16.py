"""Phase 16 Production API Integration Tests (`/api/v1/seqvisionx/*` + Legacy Preservation)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.core.db import run_migrations
from api.core.rate_limiter import reset_rate_limits
from api.main import app
from api.services.seqvisionx.model_registry import CheckpointValidationError, phase16_registry
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS


SAMPLE_EVENTS_10 = [
    {"event_time": "2019-11-05 10:00:00 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
    {"event_time": "2019-11-05 10:00:45 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
    {"event_time": "2019-11-05 10:01:30 UTC", "event_type": "cart", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
    {"event_time": "2019-11-05 10:02:10 UTC", "event_type": "view", "product_id": 1005115, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 950.00},
    {"event_time": "2019-11-05 10:03:00 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
    {"event_time": "2019-11-05 10:04:15 UTC", "event_type": "cart", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
]


@pytest.fixture(scope="module")
def client():
    run_migrations()
    reset_rate_limits()
    with TestClient(app) as c:
        email = "phase16_regression@seqvisionx.local"
        password = "RegressionPass123!"
        reg = c.post(
            "/api/v1/seqvisionx/auth/register",
            json={"email": email, "password": password, "full_name": "Phase16 Regression User"},
        )
        if reg.status_code == 201:
            token = reg.json()["access_token"]
        else:
            login = c.post(
                "/api/v1/seqvisionx/auth/login",
                json={"email": email, "password": password},
            )
            assert login.status_code == 200, login.text
            token = login.json()["access_token"]
        c.headers["Authorization"] = f"Bearer {token}"
        yield c


def _upload_and_track(client: TestClient, filename: str, raw_bytes: bytes, mime: str, tracker: list[str]) -> dict:
    r = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": (filename, io.BytesIO(raw_bytes), mime)})
    assert r.status_code == 200, r.text
    body = r.json()
    tracker.append(body["dataset_id"])
    return body


def test_1_router_registration_openapi_and_lazy_loading(client: TestClient) -> None:
    phase16_registry._loaded_bundles.clear()
    rh = client.get("/api/v1/seqvisionx/health")
    assert rh.status_code == 200
    assert rh.json()["cached_in_memory_count"] == 0
    assert rh.json()["total_registered_models"] >= 18

    schema = client.get("/openapi.json").json()
    paths = set(schema["paths"].keys())
    expected_paths = {
        "/api/v1/seqvisionx/health",
        "/api/v1/seqvisionx/datasets/upload",
        "/api/v1/seqvisionx/datasets/{dataset_id}",
        "/api/v1/seqvisionx/datasets/{dataset_id}/status",
        "/api/v1/seqvisionx/datasets/{dataset_id}/profile",
        "/api/v1/seqvisionx/datasets/{dataset_id}/detect-schema",
        "/api/v1/seqvisionx/datasets/{dataset_id}/prepare",
        "/api/v1/seqvisionx/predict",
        "/api/v1/seqvisionx/predict/early",
        "/api/v1/seqvisionx/explain",
        "/api/v1/seqvisionx/models",
        "/api/v1/seqvisionx/models/compare",
        "/api/v1/seqvisionx/monitoring/{merchant_id}",
        "/api/v1/seqvisionx/monitoring/{merchant_id}/evaluate",
    }
    assert expected_paths <= paths


def test_2_to_10_upload_csv_parquet_profiling_schema_prepare_and_delete(client: TestClient) -> None:
    created: list[str] = []
    try:
        # Invalid file rejection (extension, corrupted parquet magic, traversal)
        r_ext = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("bad.exe", io.BytesIO(b"MZ123"), "application/octet-stream")})
        assert r_ext.status_code == 400
        r_pq_bad = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("fake.parquet", io.BytesIO(b"NOT_PARQUET"), "application/octet-stream")})
        assert r_pq_bad.status_code == 400
        r_trav = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("../../evil.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
        assert r_trav.status_code == 400

        # Valid CSV raw event dataset
        csv_text = (
            "event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session\n"
            "2019-11-05 10:00:00 UTC,view,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
            "2019-11-05 10:01:00 UTC,view,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
            "2019-11-05 10:02:00 UTC,cart,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
            "2019-11-05 10:03:00 UTC,view,1002,10,electronics.phone,samsung,600.0,77,s_alpha\n"
            "2019-11-05 10:05:00 UTC,purchase,1001,10,electronics.phone,apple,900.0,77,s_alpha\n"
            "2019-11-05 11:00:00 UTC,view,2001,20,apparel.shoes,nike,120.0,88,s_beta\n"
            "2019-11-05 11:02:00 UTC,view,2002,20,apparel.shoes,adidas,110.0,88,s_beta\n"
            "2019-11-05 11:04:00 UTC,cart,2001,20,apparel.shoes,nike,120.0,88,s_beta\n"
        ).encode("utf-8")
        up_csv = _upload_and_track(client, "clicks.csv", csv_text, "text/csv", created)
        ds_id = up_csv["dataset_id"]
        assert up_csv["row_count"] == 8
        assert up_csv["duplicate_upload_detected"] is False

        # Duplicate upload detection
        up_dup = _upload_and_track(client, "clicks_copy.csv", csv_text, "text/csv", created)
        assert up_dup["duplicate_upload_detected"] is True
        assert up_dup["upload_status"] == "duplicate_reused"

        # Dataset metadata & status
        assert client.get(f"/api/v1/seqvisionx/datasets/{ds_id}").json()["row_count"] == 8
        assert client.get(f"/api/v1/seqvisionx/datasets/{ds_id}/status").json()["prepared"] is False

        # Profiling
        prof = client.get(f"/api/v1/seqvisionx/datasets/{ds_id}/profile").json()
        assert prof["row_count"] == 8
        assert prof["unique_customers"] == 2
        assert prof["unique_sessions"] == 2
        assert prof["purchase_event_available"] is True

        # Semantic schema detection (raw event log)
        sch = client.post(f"/api/v1/seqvisionx/datasets/{ds_id}/detect-schema", json={"target_merchant_domain": "rees46"}).json()
        assert sch["compatibility_verdict"] == "FULLY_COMPATIBLE"
        assert "CANONICAL_83" in sch["supported_schemas"]
        assert sch["catalogue_availability"]["brand_metadata"] is True

        # Prepare prefix stages 20/40/60/80%
        prep = client.post(f"/api/v1/seqvisionx/datasets/{ds_id}/prepare", json={"prefix_stages": [20, 40, 60, 80]}).json()
        assert prep["status"] == "prepared"
        assert prep["sessions_processed"] == 2
        assert prep["prefix_rows_generated"] == 8  # 2 sessions x 4 stages
        assert prep["canonical_83_complete"] is True
        assert prep["fabricated_features_count"] == 0
        assert prep["leakage_prevention_verified"] is True

        # DuckDB-paginated preview & prefix-masked session timeline (zero future leakage)
        prev = client.get(f"/api/v1/seqvisionx/datasets/{ds_id}/preview?page=1&page_size=3").json()
        assert prev["total_rows"] == 8 and len(prev["rows"]) == 3
        s20 = client.get(f"/api/v1/seqvisionx/datasets/{ds_id}/sessions?prefix_stage=20&session_id=s_alpha").json()
        s80 = client.get(f"/api/v1/seqvisionx/datasets/{ds_id}/sessions?prefix_stage=80&session_id=s_alpha").json()
        assert s20["selected_session"]["observed_events_count"] == 1
        assert s20["selected_session"]["hidden_future_events_count"] == 3
        assert len(s20["selected_session"]["events"]) == 1
        assert s80["selected_session"]["observed_events_count"] == 3
        assert all(ev["event_type"] != "purchase" for ev in s80["selected_session"]["events"])

        # Parquet upload without user_id/session_id -> strictly null customer & session counts (no fabrication!)
        df_pq = pd.DataFrame({
            "event_time": ["2019-11-05 10:00:00 UTC", "2019-11-05 10:01:00 UTC"],
            "event_type": ["view", "cart"],
            "product_id": [501, 501],
        })
        buf_pq = io.BytesIO()
        df_pq.to_parquet(buf_pq, index=False)
        up_pq = _upload_and_track(client, "anon_events.parquet", buf_pq.getvalue(), "application/octet-stream", created)
        ds_pq = up_pq["dataset_id"]
        assert up_pq["file_format"] == "parquet"
        prof_pq = client.get(f"/api/v1/seqvisionx/datasets/{ds_pq}/profile").json()
        assert prof_pq["unique_customers"] is None
        assert prof_pq["unique_sessions"] is None
        assert prof_pq["session_statistics"] is None

        # Semantic unit violation detection on engineered table (cart_share > 1.0 + negative count)
        bad_eng = pd.DataFrame({c: [0.0, 0.0] for c in CANONICAL_83_COLS})
        bad_eng["cart_share"] = [2.5, 3.0]
        bad_eng["n_events_prefix"] = [-2.0, 1.0]
        bad_buf = io.BytesIO()
        bad_eng.to_parquet(bad_buf, index=False)
        up_bad_sem = _upload_and_track(client, "bad_sem.parquet", bad_buf.getvalue(), "application/octet-stream", created)
        sch_bad = client.post(f"/api/v1/seqvisionx/datasets/{up_bad_sem['dataset_id']}/detect-schema", json={}).json()
        assert len(sch_bad["semantic_incompatibilities"]) >= 2
        assert sch_bad["compatibility_verdict"] != "FULLY_COMPATIBLE"

        # Deletion isolation: delete ds_id cleanly and verify ds_pq still exists
        r_del = client.delete(f"/api/v1/seqvisionx/datasets/{ds_id}")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        assert client.get(f"/api/v1/seqvisionx/datasets/{ds_id}").status_code == 404
        assert client.get(f"/api/v1/seqvisionx/datasets/{ds_pq}").status_code == 200
        created.remove(ds_id)
    finally:
        for did in list(created):
            client.delete(f"/api/v1/seqvisionx/datasets/{did}")


def test_11_to_12_model_registry_lazy_loading_and_strict_rejection(client: TestClient) -> None:
    rm = client.get("/api/v1/seqvisionx/models?merchant_domain=rees46")
    assert rm.status_code == 200
    body = rm.json()
    assert body["default_model_id"] == "di_stack_oof_lr_83"  # Never blindly selects joint model over domain-local default

    rm_rr = client.get("/api/v1/seqvisionx/models?merchant_domain=retailrocket")
    assert rm_rr.json()["default_model_id"] == "rr_di_stack_oof_lr_83"

    # Unpersisted clock-free benchmark raises structured 503 rather than falling back or retraining
    r_unavail = client.post("/api/v1/seqvisionx/predict", json={
        "model_id": "di_lgbm_78_no_clock_shortcuts",
        "events": SAMPLE_EVENTS_10,
    })
    assert r_unavail.status_code == 503
    assert "retrain" in r_unavail.json()["detail"].lower()

    # Unknown model raises 404
    r_404 = client.post("/api/v1/seqvisionx/predict", json={"model_id": "does_not_exist", "events": SAMPLE_EVENTS_10})
    assert r_404.status_code == 404

    # Temporary/partial checkpoint file validation rejects `.tmp`
    with pytest.raises(CheckpointValidationError):
        phase16_registry._validate_checkpoint_file(Path("fake_model.joblib.tmp"))


def test_13_to_18_real_inference_early_xai_calibration_and_comparison(client: TestClient) -> None:
    # Real smoke tests across ALL supported families
    smoke_models = [
        "di_stack_oof_lr_83",
        "rr_di_stack_oof_lr_83",
        "joint_stack_oof_lr_83",
        "rees_di_easp_catalogue_adapter",
        "stack_oof_lr",
        "rr_stack_oof_lr",
    ]
    for mid in smoke_models:
        rp = client.post("/api/v1/seqvisionx/predict", json={
            "model_id": mid,
            "session_id": "smoke_s1",
            "events": SAMPLE_EVENTS_10,
            "calibration_method": "platt" if mid != "rees_di_easp_catalogue_adapter" else "prior_odds",
        })
        assert rp.status_code == 200, f"{mid}: {rp.text}"
        d = rp.json()
        assert d["n_predictions"] == 1
        pred = d["predictions"][0]
        assert 0.0 < pred["predicted_purchase_probability"] < 1.0
        assert pred["decision_threshold"] != 0.5  # Validated threshold, not hardcoded 0.5
        assert pred["calibration_metadata"]["online_fitting_performed"] is False

    # Early 20/40/60/80 prediction without forced monotonicity
    re_ = client.post("/api/v1/seqvisionx/predict/early", json={
        "model_id": "di_stack_oof_lr_83",
        "session_id": "early_s1",
        "events": SAMPLE_EVENTS_10,
        "calibration_method": "prior_odds",
        "merchant_domain": "retailrocket",
    })
    assert re_.status_code == 200, re_.text
    eb = re_.json()
    assert [p["stage"] for p in eb["predictions"]] == [20, 40, 60, 80]
    assert eb["monotonicity_enforced"] is False

    # Explainability on Domain-Invariant Stacker & Phase 10 Champion (SHAP + IG completeness)
    for mid in ("di_stack_oof_lr_83", "stack_oof_lr"):
        rx = client.post("/api/v1/seqvisionx/explain", json={
            "model_id": mid,
            "session_id": "xai_s1",
            "events": SAMPLE_EVENTS_10,
            "prefix_stage": 60,
            "top_k": 5,
            "ig_steps": 16,
        })
        assert rx.status_code == 200, rx.text
        ex = rx.json()
        assert ex["completeness_error"] is not None and ex["completeness_error"] < 0.05
        assert ex["event_level_attributions"] is not None and len(ex["event_level_attributions"]) >= 1
        assert "causal" in ex["non_causal_disclaimer"].lower()
        assert "local" in ex["local_vs_global_distinction"].lower()

    # Reject explainer for model marked unsupported
    rx_bad = client.post("/api/v1/seqvisionx/explain", json={
        "model_id": "di_lgbm_78_no_clock_shortcuts",
        "events": SAMPLE_EVENTS_10,
    })
    assert rx_bad.status_code == 422

    # Calibration contract check with mocked probabilities to ensure zero online refitting across all 4 modes
    for cal_m in ("uncalibrated", "platt", "isotonic", "prior_odds"):
        with patch("api.services.seqvisionx.inference_service.score_raw_probabilities", return_value=np.array([0.22], dtype=np.float64)):
            rc = client.post("/api/v1/seqvisionx/predict", json={
                "model_id": "di_lgbm_83",
                "events": SAMPLE_EVENTS_10,
                "calibration_method": cal_m,
            })
            assert rc.status_code == 200
            assert rc.json()["predictions"][0]["calibration_metadata"]["online_fitting_performed"] is False

    # Missing-feature schema rejection (422) on partial 83-only engineered dataset scored with 125-feature model
    created: list[str] = []
    try:
        df_83 = pd.DataFrame({
            **{c: [0.0, 0.0] for c in CANONICAL_83_COLS},
            "session_id": ["p_s1", "p_s2"],
            "n_events_prefix": [3.0, 4.0],
            "prefix_len": [3, 4],
            "prefix_stage": [60, 60],
        })
        buf83 = io.BytesIO()
        df_83.to_parquet(buf83, index=False)
        up83 = _upload_and_track(client, "canon83_only.parquet", buf83.getvalue(), "application/octet-stream", created)
        ds83 = up83["dataset_id"]
        assert client.post(f"/api/v1/seqvisionx/datasets/{ds83}/prepare", json={}).status_code == 200

        # Request REES46 125-feature model -> must fail with 422 missing features
        r_miss = client.post("/api/v1/seqvisionx/predict", json={"dataset_id": ds83, "model_id": "stack_oof_lr"})
        assert r_miss.status_code == 422

        # Unlabeled comparison between compatible canonical_83 models (must omit labeled_metrics)
        r_cmp = client.post("/api/v1/seqvisionx/models/compare", json={
            "dataset_id": ds83,
            "model_ids": ["di_lgbm_83", "joint_di_lgbm_83", "stack_oof_lr"],
            "dataset_split_role": "unlabeled_inference",
        })
        assert r_cmp.status_code == 200
        cb = r_cmp.json()
        assert cb["ground_truth_labels_available"] is False
        by_m = {c["model_id"]: c for c in cb["comparisons"]}
        assert by_m["di_lgbm_83"]["compatible"] is True
        assert by_m["di_lgbm_83"]["labeled_metrics"] is None
        assert by_m["stack_oof_lr"]["compatible"] is False
    finally:
        for did in created:
            client.delete(f"/api/v1/seqvisionx/datasets/{did}")


def test_19_to_22_monitoring_security_and_backward_compatibility(client: TestClient) -> None:
    # Monitoring states
    for mid, exp_status in [
        ("merchant_a_rees_nominal", "HEALTHY"),
        ("merchant_b_retailrocket_onboard", "WARNING"),
        ("merchant_c_broken_schema", "CRITICAL"),
    ]:
        rm = client.get(f"/api/v1/seqvisionx/monitoring/{mid}")
        assert rm.status_code == 200
        mb = rm.json()
        assert mb["status"] == exp_status
        assert mb["automatic_retraining_on_drift_allowed"] is False

    # Security: Request ID header present, invalid dataset_id sanitized/rejected cleanly without path leak
    r_sec = client.get("/api/v1/seqvisionx/datasets/..%2Fetc%2Fpasswd")
    assert r_sec.status_code in (400, 404)
    assert "X-Request-ID" in r_sec.headers
    assert "C:\\Users" not in r_sec.text

    # Backward compatibility: legacy /api/* routes completely unaffected
    r_leg = client.get("/api/health")
    assert r_leg.status_code == 200
    assert r_leg.json()["status"] == "ok"
    assert r_leg.json()["num_features"] == 62
