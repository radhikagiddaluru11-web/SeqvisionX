"""Phase 16 Calibration Service.

Loads ONLY approved calibration artifacts stored under
`checkpoints/api/phase16_calibrators/approved_calibrators.json` (built offline
strictly from customer-disjoint `val_cal` partitions, never from test splits or
incoming inference data). Supports: uncalibrated, platt, isotonic, prior_odds.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import expit, logit

from src.models.domain_invariant.domain_calibrator import DomainCalibrator, apply_prior_odds_shift


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CAL_ARTIFACT_DIR = PROJECT_ROOT / "checkpoints" / "api" / "phase16_calibrators"
CAL_ARTIFACT_PATH = CAL_ARTIFACT_DIR / "approved_calibrators.json"

APPROVED_DOMAIN_PREVALENCES = {
    "rees46": 0.091442,
    "retailrocket": 0.059934,
    "joint_rees46_retailrocket": 0.075688,
}


def _cal_mask(user_ids: np.ndarray, salt: str) -> np.ndarray:
    mask = np.zeros(len(user_ids), dtype=bool)
    for i, u in enumerate(user_ids):
        mask[i] = (zlib.crc32(f"{salt}:{int(u)}".encode("utf-8")) % 2) == 0
    return mask


def _extract_platt_iso(p_cal: np.ndarray, y_cal: np.ndarray) -> dict[str, Any]:
    platt = DomainCalibrator("platt").fit(p_cal, y_cal)
    iso = DomainCalibrator("isotonic").fit(p_cal, y_cal)
    assert platt._platt is not None and iso._iso is not None
    return {
        "n_cal_fit": int(len(y_cal)),
        "platt": {
            "coef": float(platt._platt.coef_[0][0]),
            "intercept": float(platt._platt.intercept_[0]),
        },
        "isotonic": {
            "x_thresholds": [float(v) for v in iso._iso.X_thresholds_],
            "y_thresholds": [float(v) for v in iso._iso.y_thresholds_],
        },
    }


def build_approved_calibrator_artifacts(output_path: Path = CAL_ARTIFACT_PATH) -> dict[str, Any]:
    """One-time offline builder from saved `val_cal` splits (zero test access)."""
    import pandas as pd

    p15_dir = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
    rees_va_u = pd.read_parquet(PROJECT_ROOT / "datasets" / "processed" / "features_v3" / "val_features_v3.parquet", columns=["user_id"])
    rr_va_u = pd.read_parquet(PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed" / "val_rr_features.parquet", columns=["user_id"])

    r_cal = _cal_mask(rees_va_u["user_id"].to_numpy(dtype=np.int64), "rees_cal")
    rr_cal = _cal_mask(rr_va_u["user_id"].to_numpy(dtype=np.int64), "rr_cal")

    indep_r = np.load(p15_dir / "rees_indep_val_preds.npz")
    indep_rr = np.load(p15_dir / "rr_indep_val_preds.npz")
    joint = np.load(p15_dir / "joint_val_preds.npz")
    p10_va = pd.read_parquet(PROJECT_ROOT / "results" / "optimization" / "phase10" / "val_predictions_phase10.parquet")

    calibrators: dict[str, Any] = {}

    # Phase 15 domain-invariant REES46 models
    y_r = indep_r["y_val"].astype(int)
    for model_id, key in [
        ("di_stack_oof_lr_83", "p_stack"),
        ("di_lgbm_83", "p_lgbm"),
        ("di_easp_net_83", "p_easp"),
    ]:
        if key in indep_r:
            calibrators[model_id] = {
                "cal_fit_split": "rees46_val_cal_50pct_user_disjoint",
                "source_domain": "rees46",
                "source_prevalence": APPROVED_DOMAIN_PREVALENCES["rees46"],
                **_extract_platt_iso(indep_r[key][r_cal], y_r[r_cal]),
            }

    # Phase 15 domain-invariant Retailrocket models
    y_rr = indep_rr["y_val"].astype(int)
    for model_id, key in [
        ("rr_di_stack_oof_lr_83", "p_stack"),
        ("rr_di_lgbm_83", "p_lgbm"),
    ]:
        if key in indep_rr:
            calibrators[model_id] = {
                "cal_fit_split": "retailrocket_val_cal_50pct_user_disjoint",
                "source_domain": "retailrocket",
                "source_prevalence": APPROVED_DOMAIN_PREVALENCES["retailrocket"],
                **_extract_platt_iso(indep_rr[key][rr_cal], y_rr[rr_cal]),
            }

    # Phase 15 Joint cross-domain models (approved target-free prior baseline)
    y_jr = joint["y_rees_val"].astype(int)
    y_jrr = joint["y_rr_val"].astype(int)
    for model_id, kr, krr in [
        ("joint_stack_oof_lr_83", "joint_stack_oof_lr_83_rees", "joint_stack_oof_lr_83_rr"),
        ("joint_di_lgbm_83", "joint_lgbm_83_rees", "joint_lgbm_83_rr"),
    ]:
        if kr in joint and krr in joint:
            p_j = np.concatenate([joint[kr][r_cal], joint[krr][rr_cal]])
            y_j = np.concatenate([y_jr[r_cal], y_jrr[rr_cal]])
            calibrators[model_id] = {
                "cal_fit_split": "joint_val_cal_50pct_user_disjoint",
                "source_domain": "joint_rees46_retailrocket",
                "source_prevalence": APPROVED_DOMAIN_PREVALENCES["joint_rees46_retailrocket"],
                **_extract_platt_iso(p_j, y_j),
                "by_target_domain": {
                    "rees46": _extract_platt_iso(joint[kr][r_cal], y_jr[r_cal]),
                    "retailrocket": _extract_platt_iso(joint[krr][rr_cal], y_jrr[rr_cal]),
                },
            }

    # Phase 10 REES46 native models
    y_p10 = p10_va["target"].to_numpy(dtype=int)
    for model_id in ("stack_oof_lr", "stack_oof_lgb", "ens_easp_lgb_xgb", "lgbm_v3", "easp_v3"):
        if model_id in p10_va.columns:
            calibrators[model_id] = {
                "cal_fit_split": "rees46_val_cal_50pct_user_disjoint",
                "source_domain": "rees46",
                "source_prevalence": APPROVED_DOMAIN_PREVALENCES["rees46"],
                **_extract_platt_iso(p10_va[model_id].to_numpy(dtype=np.float64)[r_cal], y_p10[r_cal]),
            }

    payload = {
        "schema_version": "seqvisionx-cal-v16.1",
        "anti_leakage_policy": "approved_val_cal_only_zero_test_zero_online_fitting",
        "domain_prevalences": APPROVED_DOMAIN_PREVALENCES,
        "calibrators": calibrators,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


class CalibrationService:
    """Applies approved frozen calibration artifacts without fitting on incoming requests."""

    def __init__(self, artifact_path: Path = CAL_ARTIFACT_PATH) -> None:
        self.artifact_path = Path(artifact_path)
        self._payload: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if self._payload is None:
            if not self.artifact_path.exists():
                raise FileNotFoundError(
                    "Approved calibration artifact missing; cannot silently fit on incoming data."
                )
            self._payload = json.loads(self.artifact_path.read_text(encoding="utf-8"))
        return self._payload

    def calibrate(
        self,
        probs: np.ndarray,
        model_id: str,
        method: str = "platt",
        source_domain: str = "rees46",
        target_domain: str | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        p_raw = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if method == "uncalibrated":
            return p_raw, {
                "method": "uncalibrated",
                "cal_fit_split": None,
                "online_fitting_performed": False,
                "status": "identity_passthrough",
            }

        payload = self._load()
        entry = payload.get("calibrators", {}).get(model_id)
        prevs = payload.get("domain_prevalences", APPROVED_DOMAIN_PREVALENCES)

        if method == "prior_odds":
            pi_src = float(prevs.get(source_domain, APPROVED_DOMAIN_PREVALENCES["rees46"]))
            tgt_key = (target_domain or source_domain).lower().strip()
            pi_tgt = float(prevs.get(tgt_key, pi_src))
            adj = apply_prior_odds_shift(p_raw, pi_source=pi_src, pi_target=pi_tgt)
            return adj, {
                "method": "prior_odds",
                "source_domain": source_domain,
                "target_domain": tgt_key,
                "pi_source_approved": pi_src,
                "pi_target_approved": pi_tgt,
                "online_fitting_performed": False,
                "status": "analytic_prior_odds_applied" if tgt_key in prevs else "fallback_source_prior_no_unlabeled_target_prevalence_inferred",
            }

        if entry is None:
            return p_raw, {
                "method": "uncalibrated_fallback_no_approved_artifact",
                "requested_method": method,
                "online_fitting_performed": False,
                "status": "no_approved_calibrator_for_model",
            }

        spec = entry
        if target_domain and target_domain in entry.get("by_target_domain", {}):
            spec = entry["by_target_domain"][target_domain]

        if method == "platt":
            c = float(spec["platt"]["coef"])
            b = float(spec["platt"]["intercept"])
            cal_p = np.clip(expit(b + c * logit(p_raw)), 1e-6, 1.0 - 1e-6)
            return cal_p, {
                "method": "platt",
                "cal_fit_split": entry["cal_fit_split"],
                "platt_coef": round(c, 6),
                "platt_intercept": round(b, 6),
                "online_fitting_performed": False,
                "status": "approved_artifact_applied",
            }

        if method == "isotonic":
            xs = np.asarray(spec["isotonic"]["x_thresholds"], dtype=np.float64)
            ys = np.asarray(spec["isotonic"]["y_thresholds"], dtype=np.float64)
            cal_p = np.clip(np.interp(p_raw, xs, ys), 1e-6, 1.0 - 1e-6)
            return cal_p, {
                "method": "isotonic",
                "cal_fit_split": entry["cal_fit_split"],
                "n_knot_points": int(len(xs)),
                "online_fitting_performed": False,
                "status": "approved_artifact_applied",
            }

        raise ValueError(f"Unsupported calibration method: {method!r}")


calibration_service = CalibrationService()
