"""Phase 15 Section 11: Multi-Merchant Production Onboarding & Drift Monitoring System."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation.cross_dataset.domain_shift import compute_psi_and_jsd
from src.models.domain_invariant.domain_calibrator import compute_calibration_metrics
from src.models.domain_invariant.feature_adapter import DomainInvariantFeatureAdapter
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"


@dataclass(frozen=True)
class MonitoringThresholds:
    max_missing_canon_cols_warn: int = 0
    max_missing_value_rate_warn: float = 0.01
    max_missing_value_rate_crit: float = 0.05
    feature_psi_warn: float = 0.10
    feature_psi_crit: float = 0.25
    pred_psi_warn: float = 0.10
    pred_psi_crit: float = 0.25
    prevalence_rel_shift_warn: float = 0.20
    prevalence_rel_shift_crit: float = 0.45
    ece_warn: float = 0.025
    ece_crit: float = 0.050


class MerchantOnboardingMonitor:
    """Monitors incoming merchant batches without triggering blind automatic retraining."""

    def __init__(
        self,
        model_version: str,
        ref_features: pd.DataFrame,
        ref_probs: np.ndarray,
        ref_prevalence: float,
        thresholds: MonitoringThresholds = MonitoringThresholds(),
    ) -> None:
        self.model_version = model_version
        self.thresholds = thresholds
        self.canon_cols = list(CANONICAL_83_COLS)
        self.ref_features = ref_features[self.canon_cols].copy()
        self.ref_probs = np.asarray(ref_probs, dtype=np.float64)
        self.ref_prevalence = float(ref_prevalence)
        self.adapter = DomainInvariantFeatureAdapter(include_clock_shortcuts=True)

    def evaluate_batch(
        self,
        merchant_id: str,
        df_batch: pd.DataFrame,
        p_pred: np.ndarray | None = None,
        y_true: np.ndarray | None = None,
        catalogue_present: bool = False,
    ) -> dict[str, Any]:
        alerts: list[dict[str, str]] = []
        comp = self.adapter.inspect_compatibility(df_batch)

        if not comp["compatible"]:
            alerts.append({
                "level": "CRITICAL",
                "code": "SCHEMA_INCOMPATIBLE",
                "detail": f"Missing {comp['missing_count']} canonical columns: {comp['missing_cols'][:5]}",
            })

        null_rates = {c: float(df_batch[c].isna().mean()) for c in self.canon_cols if c in df_batch.columns and df_batch[c].isna().any()}
        max_null = max(null_rates.values()) if null_rates else 0.0
        if max_null >= self.thresholds.max_missing_value_rate_crit:
            alerts.append({"level": "CRITICAL", "code": "HIGH_MISSINGNESS", "detail": f"max_null_rate={max_null:.4f}"})
        elif max_null >= self.thresholds.max_missing_value_rate_warn:
            alerts.append({"level": "WARNING", "code": "ELEVATED_MISSINGNESS", "detail": f"max_null_rate={max_null:.4f}"})

        # Feature distribution drift (PSI against reference over present columns)
        psis: dict[str, float] = {}
        for c in self.canon_cols:
            if c in df_batch.columns:
                psi, _ = compute_psi_and_jsd(self.ref_features[c].to_numpy(), df_batch[c].to_numpy())
                psis[c] = psi
        mean_psi = float(np.mean(list(psis.values()))) if psis else 1.0
        n_severe = sum(1 for v in psis.values() if v >= self.thresholds.feature_psi_crit)
        if mean_psi >= self.thresholds.feature_psi_crit:
            alerts.append({"level": "CRITICAL", "code": "SEVERE_FEATURE_DRIFT", "detail": f"mean_psi={mean_psi:.4f}, severe_cols={n_severe}"})
        elif mean_psi >= self.thresholds.feature_psi_warn or n_severe >= 10:
            alerts.append({"level": "WARNING", "code": "MODERATE_FEATURE_DRIFT", "detail": f"mean_psi={mean_psi:.4f}, severe_cols={n_severe}"})

        # Prediction drift & Calibration degradation
        pred_psi = None
        cal_metrics = None
        prev_rel = None
        if p_pred is not None:
            pred_psi, _ = compute_psi_and_jsd(self.ref_probs, np.asarray(p_pred, dtype=np.float64))
            if pred_psi >= self.thresholds.pred_psi_crit:
                alerts.append({"level": "CRITICAL", "code": "SEVERE_PREDICTION_DRIFT", "detail": f"pred_psi={pred_psi:.4f}"})
            elif pred_psi >= self.thresholds.pred_psi_warn:
                alerts.append({"level": "WARNING", "code": "MODERATE_PREDICTION_DRIFT", "detail": f"pred_psi={pred_psi:.4f}"})

        if y_true is not None and p_pred is not None:
            y_arr = np.asarray(y_true, dtype=int)
            obs_prev = float(y_arr.mean())
            prev_rel = abs(obs_prev - self.ref_prevalence) / max(self.ref_prevalence, 1e-6)
            if prev_rel >= self.thresholds.prevalence_rel_shift_crit:
                alerts.append({"level": "CRITICAL", "code": "PREVALENCE_SHIFT_RECALIBRATION_NEEDED", "detail": f"obs_prev={obs_prev:.4f} vs ref={self.ref_prevalence:.4f}"})
            elif prev_rel >= self.thresholds.prevalence_rel_shift_warn:
                alerts.append({"level": "WARNING", "code": "PREVALENCE_SHIFT", "detail": f"obs_prev={obs_prev:.4f} vs ref={self.ref_prevalence:.4f}"})

            cal_metrics = compute_calibration_metrics(y_arr, p_pred)
            if cal_metrics["ece"] >= self.thresholds.ece_crit:
                alerts.append({"level": "CRITICAL", "code": "CALIBRATION_DEGRADATION", "detail": f"ECE={cal_metrics['ece']:.4f} >= {self.thresholds.ece_crit}"})
            elif cal_metrics["ece"] >= self.thresholds.ece_warn:
                alerts.append({"level": "WARNING", "code": "CALIBRATION_WARNING", "detail": f"ECE={cal_metrics['ece']:.4f} >= {self.thresholds.ece_warn}"})

        status = "CRITICAL" if any(a["level"] == "CRITICAL" for a in alerts) else ("WARNING" if alerts else "HEALTHY")
        return {
            "merchant_id": merchant_id,
            "model_version": self.model_version,
            "catalogue_adapter_active": bool(catalogue_present),
            "status": status,
            "schema_compatible": comp["compatible"],
            "n_batch_rows": int(len(df_batch)),
            "max_missing_value_rate": round(float(max_null), 6),
            "mean_feature_psi": round(float(mean_psi), 5),
            "n_severe_shifted_features": int(n_severe),
            "prediction_psi": pred_psi,
            "relative_prevalence_change": round(float(prev_rel), 4) if prev_rel is not None else None,
            "calibration_ece": cal_metrics["ece"] if cal_metrics else None,
            "alerts": alerts,
            "governance_action": "RETAIN_CURRENT_MODEL_AND_RUN_HELD_OUT_RECALIBRATION_VALIDATION" if status != "HEALTHY" else "SERVING_NOMINAL",
        }


def run_monitoring_specification(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
) -> dict[str, Any]:
    """Generate monitoring specification & execute dry-run validation scenarios."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 SECTION 11: PRODUCTION MONITORING SPECIFICATION & DRY-RUN ===", flush=True)

    canon_cols = list(CANONICAL_83_COLS)
    rees_va = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", *canon_cols]).iloc[:10000].reset_index(drop=True)
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["target", *canon_cols]).iloc[:10000].reset_index(drop=True)

    lgb_j = joblib.load(ckpt_dir / "joint_di_lgbm.joblib")
    p_ref = lgb_j.predict_proba(rees_va[canon_cols].to_numpy(dtype=np.float32))[:, 1]
    p_rr = lgb_j.predict_proba(rr_va[canon_cols].to_numpy(dtype=np.float32))[:, 1]

    mon = MerchantOnboardingMonitor(
        model_version="seqvisionx-di-v15.1",
        ref_features=rees_va,
        ref_probs=p_ref,
        ref_prevalence=float(rees_va["target"].mean()),
    )

    clean_dryrun = mon.evaluate_batch("merchant_a_rees_nominal", rees_va, p_pred=p_ref, y_true=rees_va["target"].to_numpy(), catalogue_present=True)
    new_merchant_dryrun = mon.evaluate_batch("merchant_b_retailrocket_onboard", rr_va, p_pred=p_rr, y_true=rr_va["target"].to_numpy(), catalogue_present=False)
    broken_df = rr_va.drop(columns=canon_cols[:5])
    broken_dryrun = mon.evaluate_batch("merchant_c_broken_schema", broken_df, p_pred=None, catalogue_present=False)

    spec = {
        "model_version": "seqvisionx-di-v15.1",
        "retraining_governance": {
            "automatic_retraining_on_drift_allowed": False,
            "promotion_requires_customer_disjoint_validation_and_cal_gate": True,
            "required_checks": [
                "canonical_83_schema_match",
                "null_rate_under_threshold",
                "feature_and_prediction_psi_tracked",
                "platt_or_prior_odds_recalibration_on_val_cal",
                "zero_test_leakage_audit",
            ],
        },
        "thresholds": asdict(MonitoringThresholds()),
        "dry_run_scenarios": {
            "1_healthy_merchant": clean_dryrun,
            "2_new_merchant_domain_shift": new_merchant_dryrun,
            "3_incompatible_schema_rejection": broken_dryrun,
        },
    }
    (out_dir / "monitoring_specification.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec
