"""End-to-end integration tests for all SeqVisionX FastAPI endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app


SAMPLE_EVENTS = [
    {"event_time": "2019-11-05 10:00:00 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
    {"event_time": "2019-11-05 10:01:20 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
    {"event_time": "2019-11-05 10:02:10 UTC", "event_type": "cart", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_metadata_endpoints(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "easp_net" in body["models_loaded"]
    assert "lightgbm" in body["models_loaded"]
    assert body["num_features"] == 62

    rm = client.get("/api/model-metrics")
    assert rm.status_code == 200
    assert rm.json()["data_mode"] == "actual_experimental_results"
    assert "easp_net" in rm.json()["models"]

    ri = client.get("/api/model-information")
    assert ri.status_code == 200
    assert ri.json()["feature_count"] == 62

    rds = client.get("/api/dataset-summary")
    assert rds.status_code == 200
    assert rds.json()["raw_profile"]["total_records"] == 109950743

    rss = client.get("/api/sample-sequences?limit=4")
    assert rss.status_code == 200
    assert len(rss.json()["sequences"]) >= 2


def test_predict_and_explain_all_key_models(client: TestClient) -> None:
    for m in ("easp_net", "lightgbm", "seqdt", "gru", "transformer"):
        rp = client.post("/api/predict", json={"session_id": "test_s1", "model_name": m, "events": SAMPLE_EVENTS})
        assert rp.status_code == 200, rp.text
        d = rp.json()
        assert 0.0 <= d["predicted_probability"] <= 1.0
        assert d["model_used"] == m
        assert d["prefix_length"] == 3

    for m in ("easp_net", "lightgbm", "seqdt"):
        re_ = client.post("/api/explain", json={"session_id": "test_s1", "model_name": m, "events": SAMPLE_EVENTS})
        assert re_.status_code == 200, re_.text
        ex = re_.json()
        assert len(ex["event_contributions"]) == 3
        assert "causal" in ex["limitations"].lower()
        if m == "easp_net":
            assert ex["adaptive_gate_weights"] is not None
            assert ex["tree_decision_path"] is not None
        if m == "seqdt":
            assert ex["tree_decision_path"] is not None


def test_upload_and_preprocess_csv_and_validation_errors(client: TestClient) -> None:
    bad_csv = b"wrong_col1,wrong_col2\n1,2\n"
    r_bad = client.post("/api/upload-dataset", files={"file": ("bad.csv", io.BytesIO(bad_csv), "text/csv")})
    assert r_bad.status_code == 400

    good_csv = (
        "event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session\n"
        "2019-11-05 10:00:00 UTC,view,1001,10,electronics.phone,apple,900.0,77,s1\n"
        "2019-11-05 10:02:00 UTC,view,1001,10,electronics.phone,apple,900.0,77,s1\n"
        "2019-11-05 10:05:00 UTC,cart,1001,10,electronics.phone,apple,900.0,77,s1\n"
    ).encode("utf-8")
    r_up = client.post("/api/upload-dataset", files={"file": ("demo.csv", io.BytesIO(good_csv), "text/csv")})
    assert r_up.status_code == 200, r_up.text
    ds_id = r_up.json()["dataset_id"]
    try:
        assert r_up.json()["total_records"] == 3

        r_pp = client.post("/api/preprocess", json={"dataset_id": ds_id, "inactivity_timeout_seconds": 1800})
        assert r_pp.status_code == 200, r_pp.text
        assert r_pp.json()["reconstructed_sessions"] == 1
        assert len(r_pp.json()["sample_sequences"]) == 1
    finally:
        uploads_dir = Path("datasets/uploads")
        for f in uploads_dir.glob(f"{ds_id}*"):
            f.unlink(missing_ok=True)
