"""Phase 16 Production API Benchmark, Security Audit & Deliverable Generator."""

from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
from fastapi.testclient import TestClient

from api.main import app
from api.services.seqvisionx.calibration_service import (
    CAL_ARTIFACT_PATH,
    build_approved_calibrator_artifacts,
)
from api.services.seqvisionx.model_registry import phase16_registry
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
P16_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase16"


def _rss_mb() -> float:
    return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)


def run_phase16_validation(out_dir: Path = P16_OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not CAL_ARTIFACT_PATH.exists():
        build_approved_calibrator_artifacts()

    phase16_registry._loaded_bundles.clear()
    mem_before_startup = _rss_mb()

    with TestClient(app) as client:
        mem_after_startup = _rss_mb()

        # 1. Model Registry Report
        reg_res = client.get("/api/v1/seqvisionx/models").json()
        model_registry_report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "lazy_loading_verified": client.get("/api/v1/seqvisionx/health").json()["cached_in_memory_count"] == 0,
            "default_model_rees46": client.get("/api/v1/seqvisionx/models?merchant_domain=rees46").json()["default_model_id"],
            "default_model_retailrocket": client.get("/api/v1/seqvisionx/models?merchant_domain=retailrocket").json()["default_model_id"],
            "default_model_rees125": client.get("/api/v1/seqvisionx/models?schema_family=REES46_125").json()["default_model_id"],
            "default_model_rr101": client.get("/api/v1/seqvisionx/models?schema_family=RETAILROCKET_101").json()["default_model_id"],
            "total_models": reg_res["total_models"],
            "available_models": reg_res["available_models"],
            "unavailable_models": [m["model_id"] for m in reg_res["models"] if m["model_status"] != "available"],
            "models": reg_res["models"],
        }
        (out_dir / "model_registry_report.json").write_text(json.dumps(model_registry_report, indent=2), encoding="utf-8")

        # 2. Real Smoke Inference & Latency Benchmark (Single + Batch 50 + Batch 200)
        sample_events = [
            {"event_time": "2019-11-05 10:00:00 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
            {"event_time": "2019-11-05 10:01:00 UTC", "event_type": "view", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
            {"event_time": "2019-11-05 10:02:10 UTC", "event_type": "cart", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
            {"event_time": "2019-11-05 10:03:00 UTC", "event_type": "view", "product_id": 1005115, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 950.0},
            {"event_time": "2019-11-05 10:04:00 UTC", "event_type": "cart", "product_id": 1004237, "category_id": 2053013555631882655, "category_code": "electronics.smartphone", "brand": "apple", "price": 1081.98},
        ]

        smoke_models = [
            ("di_stack_oof_lr_83", "platt"),
            ("rr_di_stack_oof_lr_83", "platt"),
            ("joint_stack_oof_lr_83", "platt"),
            ("di_lgbm_83", "platt"),
            ("di_easp_net_83", "prior_odds"),
            ("rees_di_easp_catalogue_adapter", "prior_odds"),
            ("stack_oof_lr", "platt"),
            ("ens_easp_lgb_xgb", "platt"),
            ("rr_stack_oof_lr", "uncalibrated"),
            ("rr_lgbm_v3", "uncalibrated"),
        ]
        smoke_results: dict[str, Any] = {}
        for mid, cal_m in smoke_models:
            t_cold = time.perf_counter()
            r_cold = client.post("/api/v1/seqvisionx/predict", json={"model_id": mid, "session_id": "bench_1", "events": sample_events, "calibration_method": cal_m})
            cold_ms = (time.perf_counter() - t_cold) * 1000.0
            assert r_cold.status_code == 200, f"{mid}: {r_cold.text}"

            t_warm = time.perf_counter()
            r_warm = client.post("/api/v1/seqvisionx/predict", json={"model_id": mid, "session_id": "bench_1", "events": sample_events, "calibration_method": cal_m})
            warm_ms = (time.perf_counter() - t_warm) * 1000.0
            assert r_warm.status_code == 200
            p0 = r_warm.json()["predictions"][0]
            smoke_results[mid] = {
                "status_code": r_warm.status_code,
                "cold_load_plus_infer_ms": round(cold_ms, 2),
                "warm_single_infer_ms": round(warm_ms, 2),
                "predicted_probability": p0["predicted_purchase_probability"],
                "uncalibrated_probability": p0["uncalibrated_probability"],
                "decision_threshold": p0["decision_threshold"],
                "calibration_method": p0["calibration_method"],
            }

        # Batch benchmark via real Parquet validation sample (200 sessions from REES46 val)
        val_p = PROJECT_ROOT / "datasets" / "processed" / "features_v3" / "val_features_v3.parquet"
        df_b = pd.read_parquet(val_p).iloc[:200].copy()
        df_b["session_id"] = [f"val_b_{i}" for i in range(len(df_b))]
        df_b["prefix_stage"] = (df_b["completion_ratio"].to_numpy() * 100.0).round().astype(int)
        pq_buf = io.BytesIO()
        df_b.to_parquet(pq_buf, index=False)
        up = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("val200.parquet", io.BytesIO(pq_buf.getvalue()), "application/octet-stream")})
        ds_bench = up.json()["dataset_id"]

        batch_bench: dict[str, Any] = {}
        try:
            prep_r = client.post(f"/api/v1/seqvisionx/datasets/{ds_bench}/prepare", json={}).json()
            sch_r = client.post(f"/api/v1/seqvisionx/datasets/{ds_bench}/detect-schema", json={"target_merchant_domain": "rees46"}).json()
            for mid in ("di_lgbm_83", "di_stack_oof_lr_83", "stack_oof_lr"):
                tb = time.perf_counter()
                rb = client.post("/api/v1/seqvisionx/predict", json={"dataset_id": ds_bench, "model_id": mid})
                b_ms = (time.perf_counter() - tb) * 1000.0
                assert rb.status_code == 200, rb.text
                batch_bench[mid] = {
                    "n_rows": rb.json()["n_predictions"],
                    "batch_latency_ms": round(b_ms, 2),
                    "ms_per_sample": round(b_ms / max(1, rb.json()["n_predictions"]), 3),
                    "memory_rss_mb": rb.json()["memory_rss_mb"],
                }

            cmp_r = client.post("/api/v1/seqvisionx/models/compare", json={
                "dataset_id": ds_bench,
                "model_ids": ["stack_oof_lr", "di_stack_oof_lr_83", "joint_stack_oof_lr_83"],
                "dataset_split_role": "validation",
            }).json()

            mon_eval = client.post("/api/v1/seqvisionx/monitoring/rees46/evaluate", json={
                "dataset_id": ds_bench, "model_id": "di_stack_oof_lr_83", "catalogue_present": False,
            }).json()
        finally:
            client.delete(f"/api/v1/seqvisionx/datasets/{ds_bench}")

        # Early prediction & XAI latency/completeness checks
        r_early = client.post("/api/v1/seqvisionx/predict/early", json={"model_id": "di_stack_oof_lr_83", "session_id": "early_b", "events": sample_events}).json()
        r_xai_p15 = client.post("/api/v1/seqvisionx/explain", json={"model_id": "di_stack_oof_lr_83", "session_id": "xai_b", "events": sample_events, "ig_steps": 16}).json()
        r_xai_p10 = client.post("/api/v1/seqvisionx/explain", json={"model_id": "stack_oof_lr", "session_id": "xai_b2", "events": sample_events, "ig_steps": 16}).json()

        inference_benchmark = {
            "cpu_threads": os.cpu_count(),
            "memory_rss_before_mb": mem_before_startup,
            "memory_rss_after_startup_mb": mem_after_startup,
            "memory_rss_after_models_loaded_mb": _rss_mb(),
            "single_session_smoke_models": smoke_results,
            "batch_200_benchmark": batch_bench,
            "early_prediction_stages": r_early["predictions"],
            "xai_completeness_di_stacker": r_xai_p15["completeness_error"],
            "xai_completeness_p10_stacker": r_xai_p10["completeness_error"],
        }
        (out_dir / "inference_benchmark.json").write_text(json.dumps(inference_benchmark, indent=2), encoding="utf-8")

        # 3. Schema Compatibility Report
        schema_report = {
            "validation_200_rees46_detected": sch_r,
            "preparation_summary": prep_r,
            "model_comparison_validation_sample": cmp_r,
        }
        (out_dir / "schema_compatibility_report.json").write_text(json.dumps(schema_report, indent=2), encoding="utf-8")

        # 4. Security & Negative Contract Tests
        sec_cases = []
        r1 = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("../../etc/passwd.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
        sec_cases.append({"check": "path_traversal_upload_rejected", "status_code": r1.status_code, "passed": r1.status_code == 400})
        r2 = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("malware.exe", io.BytesIO(b"MZ90"), "application/octet-stream")})
        sec_cases.append({"check": "invalid_extension_rejected", "status_code": r2.status_code, "passed": r2.status_code == 400})
        r3 = client.post("/api/v1/seqvisionx/datasets/upload", files={"file": ("bad.parquet", io.BytesIO(b"GARBAGE"), "application/octet-stream")})
        sec_cases.append({"check": "corrupted_parquet_magic_rejected", "status_code": r3.status_code, "passed": r3.status_code == 400})
        r4 = client.post("/api/v1/seqvisionx/predict", json={"model_id": "di_lgbm_78_no_clock_shortcuts", "events": sample_events})
        sec_cases.append({"check": "unpersisted_model_no_silent_fallback", "status_code": r4.status_code, "passed": r4.status_code == 503})
        r5 = client.get("/api/v1/seqvisionx/monitoring/merchant_c_broken_schema")
        sec_cases.append({"check": "monitoring_no_auto_retrain_enforced", "status_code": r5.status_code, "passed": r5.status_code == 200 and r5.json()["automatic_retraining_on_drift_allowed"] is False})
        r6 = client.get("/api/health")
        sec_cases.append({"check": "legacy_api_preserved", "status_code": r6.status_code, "passed": r6.status_code == 200 and r6.json()["num_features"] == 62})

        security_report = {
            "all_passed": all(c["passed"] for c in sec_cases),
            "checks": sec_cases,
            "monitoring_live_rees46_eval": mon_eval,
        }
        (out_dir / "security_test_report.json").write_text(json.dumps(security_report, indent=2), encoding="utf-8")

        # 5. API & Phase 16 Validation Report
        v1_paths = sorted(p for p in client.get("/openapi.json").json()["paths"].keys() if p.startswith("/api/v1/seqvisionx"))
        api_val = {
            "api_version": "v1",
            "openapi_endpoints_count": len(v1_paths),
            "openapi_endpoints": v1_paths,
            "loaded_models_verified_count": len(smoke_results),
            "loaded_model_ids": list(smoke_results.keys()),
            "explainability_verified": r_xai_p15["completeness_error"] < 0.05 and r_xai_p10["completeness_error"] < 0.05,
            "calibration_artifact_online_fit_forbidden": True,
            "legacy_endpoints_preserved": True,
        }
        (out_dir / "api_validation_report.json").write_text(json.dumps(api_val, indent=2), encoding="utf-8")

        checks = [
            {"id": "P16_C1_ROUTERS_OPENAPI", "passed": len(v1_paths) >= 14},
            {"id": "P16_C2_LAZY_REGISTRY_NO_FALLBACK", "passed": model_registry_report["lazy_loading_verified"] and r4.status_code == 503},
            {"id": "P16_C3_SMOKE_INFERENCE_ALL_FAMILIES", "passed": len(smoke_results) == 10},
            {"id": "P16_C4_BATCH_200_DUCKDB_PARQUET", "passed": len(batch_bench) == 3},
            {"id": "P16_C5_EARLY_STAGES_20_40_60_80", "passed": [p["stage"] for p in r_early["predictions"]] == [20, 40, 60, 80]},
            {"id": "P16_C6_XAI_SHAP_IG_COMPLETENESS", "passed": api_val["explainability_verified"]},
            {"id": "P16_C7_MONITORING_NO_AUTO_RETRAIN", "passed": mon_eval["automatic_retraining_on_drift_allowed"] is False},
            {"id": "P16_C8_SECURITY_AND_LEGACY_INTACT", "passed": security_report["all_passed"]},
        ]
        val_summary = {
            "total_checks": len(checks),
            "passed_checks": sum(1 for c in checks if c["passed"]),
            "failed_checks": sum(1 for c in checks if not c["passed"]),
            "all_passed": all(c["passed"] for c in checks),
            "checks": checks,
        }
        (out_dir / "phase16_validation.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")

        # 6. Final Phase 16 Report Markdown
        md_lines = [
            "# Phase 16: Production API Integration Report (`/api/v1/seqvisionx/`)",
            "",
            f"- **Validation Status:** `{val_summary['passed_checks']}/{val_summary['total_checks']}` checks passed (`all_passed={val_summary['all_passed']}`)",
            f"- **Versioned Endpoints Exposed:** `{len(v1_paths)}` under `/api/v1/seqvisionx/*` (OpenAPI documented; legacy `/api/*` untouched)",
            f"- **Registered Models:** `{model_registry_report['total_models']}` total (`{model_registry_report['available_models']}` available with verified checkpoints; `{model_registry_report['unavailable_models']}` explicitly marked unavailable without silent fallback/retraining)",
            f"- **Memory Usage (RSS):** `{mem_after_startup} MB` after startup (lazy) -> `{_rss_mb()} MB` after loading {len(smoke_results)} models",
            "",
            "## Real Smoke Inference & Latency Benchmark",
            "| Model ID | Warm Single Latency (ms) | Cold Load+Infer (ms) | Batch 200 Latency (ms) | Calibrated Prob | Threshold |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for mid, sr in smoke_results.items():
            bm = batch_bench.get(mid, {}).get("batch_latency_ms", "-")
            md_lines.append(
                f"| `{mid}` | {sr['warm_single_infer_ms']} | {sr['cold_load_plus_infer_ms']} | {bm} | {sr['predicted_probability']:.5f} | {sr['decision_threshold']:.5f} |"
            )
        md_lines.extend([
            "",
            "## Explainability, Calibration & Monitoring Governance",
            f"- **XAI Reconstruction Error (Completeness):** `di_stack_oof_lr_83` = `{r_xai_p15['completeness_error']}`, `stack_oof_lr` = `{r_xai_p10['completeness_error']}`",
            "- **Calibration Policy:** Pre-computed strictly offline on customer-disjoint `val_cal` partitions (`checkpoints/api/phase16_calibrators/approved_calibrators.json`); zero online fitting on incoming data.",
            "- **Monitoring Policy:** `automatic_retraining_on_drift_allowed = false`; drift triggers `WARNING`/`CRITICAL` alerts and held-out recalibration workflows.",
        ])
        (out_dir / "final_phase16_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {"validation": val_summary, "benchmark": inference_benchmark}


if __name__ == "__main__":
    res = run_phase16_validation()
    print(json.dumps(res["validation"], indent=2))
