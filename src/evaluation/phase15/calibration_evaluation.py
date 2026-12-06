"""Phase 15 Section 7: Probability Calibration Evaluation Across Domains (Strict User-Disjoint Cal/Eval)."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.domain_invariant.domain_calibrator import (
    DomainCalibrator,
    apply_prior_odds_shift,
    compute_calibration_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def _customer_50_50_masks(user_ids: np.ndarray, salt: str) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition validation customers 50/50 into cal_fit vs cal_eval with 0 overlap."""
    cal_mask = np.zeros(len(user_ids), dtype=bool)
    for i, u in enumerate(user_ids):
        cal_mask[i] = (zlib.crc32(f"{salt}:{int(u)}".encode("utf-8")) % 2) == 0
    return cal_mask, ~cal_mask


def _eval_calibration_suite(
    y: np.ndarray,
    p_raw: np.ndarray,
    cal_mask: np.ndarray,
    eval_mask: np.ndarray,
    pi_source: float,
    pi_target: float,
) -> dict[str, Any]:
    y_cal, p_cal = y[cal_mask], p_raw[cal_mask]
    y_ev, p_ev = y[eval_mask], p_raw[eval_mask]

    uncal_m = compute_calibration_metrics(y_ev, p_ev)
    platt = DomainCalibrator("platt").fit(p_cal, y_cal)
    platt_m = compute_calibration_metrics(y_ev, platt.transform(p_ev))
    iso = DomainCalibrator("isotonic").fit(p_cal, y_cal)
    iso_m = compute_calibration_metrics(y_ev, iso.transform(p_ev))
    prior_m = compute_calibration_metrics(y_ev, apply_prior_odds_shift(p_ev, pi_source=pi_source, pi_target=pi_target))

    return {
        "n_cal_fit": int(cal_mask.sum()),
        "n_eval": int(eval_mask.sum()),
        "uncalibrated": uncal_m,
        "platt_scaling": platt_m,
        "isotonic_regression": iso_m,
        "prior_odds_shift_analytic": prior_m,
    }


def run_calibration_evaluation(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
) -> dict[str, Any]:
    """Evaluate Uncalibrated, Platt, Isotonic, and Analytic Prior-Odds Shift on disjoint val_eval."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 SECTION 7: CROSS-DOMAIN CALIBRATION EVALUATION (VAL CAL->EVAL) ===", flush=True)

    rees_va_u = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["user_id", "target"])
    rr_va_u = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["user_id", "target"])

    r_cal_m, r_ev_m = _customer_50_50_masks(rees_va_u["user_id"].to_numpy(dtype=np.int64), "rees_cal")
    rr_cal_m, rr_ev_m = _customer_50_50_masks(rr_va_u["user_id"].to_numpy(dtype=np.int64), "rr_cal")

    r_overlap = len(set(rees_va_u.loc[r_cal_m, "user_id"]) & set(rees_va_u.loc[r_ev_m, "user_id"]))
    rr_overlap = len(set(rr_va_u.loc[rr_cal_m, "user_id"]) & set(rr_va_u.loc[rr_ev_m, "user_id"]))
    assert r_overlap == 0 and rr_overlap == 0

    indep_r = np.load(ckpt_dir / "rees_indep_val_preds.npz")
    indep_rr = np.load(ckpt_dir / "rr_indep_val_preds.npz")
    joint = np.load(ckpt_dir / "joint_val_preds.npz")
    xfer = np.load(ckpt_dir / "transfer_val_preds.npz")

    y_r = indep_r["y_val"].astype(int)
    y_rr = indep_rr["y_val"].astype(int)
    pi_rees = 0.091442  # REES46 train prevalence
    pi_rr = 0.059934    # Retailrocket train prevalence
    pi_joint = 0.5 * (pi_rees + pi_rr)

    settings = {
        "rees46_independent_stack83": _eval_calibration_suite(y_r, indep_r["p_stack"], r_cal_m, r_ev_m, pi_rees, pi_rees),
        "retailrocket_independent_stack83": _eval_calibration_suite(y_rr, indep_rr["p_stack"], rr_cal_m, rr_ev_m, pi_rr, pi_rr),
        "joint_stack83_on_rees46": _eval_calibration_suite(y_r, joint["joint_stack_oof_lr_83_rees"], r_cal_m, r_ev_m, pi_joint, pi_rees),
        "joint_stack83_on_retailrocket": _eval_calibration_suite(y_rr, joint["joint_stack_oof_lr_83_rr"], rr_cal_m, rr_ev_m, pi_joint, pi_rr),
        "zeroshot_rees_to_rr_stack83": _eval_calibration_suite(y_rr, xfer["p_a_stack"], rr_cal_m, rr_ev_m, pi_rees, pi_rr),
        "zeroshot_rr_to_rees_stack83": _eval_calibration_suite(y_r, xfer["p_b_stack"], r_cal_m, r_ev_m, pi_rr, pi_rees),
    }

    for k, d in settings.items():
        print(
            f"  [{k:34s}] ECE: uncal={d['uncalibrated']['ece']:.4f} -> platt={d['platt_scaling']['ece']:.4f} / iso={d['isotonic_regression']['ece']:.4f} / prior_odds={d['prior_odds_shift_analytic']['ece']:.4f}",
            flush=True,
        )

    out = {
        "evaluation_scope": "strict_customer_disjoint_val_cal_to_val_eval_zero_test_access",
        "cal_eval_user_overlap": {"rees46": r_overlap, "retailrocket": rr_overlap},
        "domain_prevalences_train": {"rees46": pi_rees, "retailrocket": pi_rr, "joint_balanced": pi_joint},
        "calibration_settings": settings,
    }
    (out_dir / "calibration_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
