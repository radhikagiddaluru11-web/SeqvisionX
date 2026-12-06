"""Phase 15 Section 8: Prefix-Stage Performance Retention (20%, 40%, 60%, 80% on Val)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.phase14.statistical_tests import evaluate_full_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def run_prefix_evaluation(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
) -> dict[str, Any]:
    """Evaluate Independent, Joint, and Cross-Domain Transfer 83-feature models at 20/40/60/80%."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 SECTION 8: PREFIX-STAGE RETENTION (20/40/60/80% VAL) ===", flush=True)

    indep_r = np.load(ckpt_dir / "rees_indep_val_preds.npz")
    indep_rr = np.load(ckpt_dir / "rr_indep_val_preds.npz")
    joint = np.load(ckpt_dir / "joint_val_preds.npz")
    xfer = np.load(ckpt_dir / "transfer_val_preds.npz")

    y_r = indep_r["y_val"].astype(int)
    r_r = indep_r["completion_ratio"].astype(float)
    y_rr = indep_rr["y_val"].astype(int)
    r_rr = indep_rr["completion_ratio"].astype(float)

    rees_series = {
        "indep_lgbm_83": indep_r["p_lgbm"],
        "indep_easp_83": indep_r["p_easp"],
        "indep_stack_83": indep_r["p_stack"],
        "joint_lgbm_83": joint["joint_lgbm_83_rees"],
        "joint_stack_83": joint["joint_stack_oof_lr_83_rees"],
        "zeroshot_rr2rees_stack_83": xfer["p_b_stack"],
    }
    rr_series = {
        "indep_lgbm_83": indep_rr["p_lgbm"],
        "indep_easp_83": indep_rr["p_easp"],
        "indep_stack_83": indep_rr["p_stack"],
        "joint_lgbm_83": joint["joint_lgbm_83_rr"],
        "joint_stack_83": joint["joint_stack_oof_lr_83_rr"],
        "zeroshot_rees2rr_stack_83": xfer["p_a_stack"],
    }

    def _by_stage(y: np.ndarray, ratios: np.ndarray, s_map: dict[str, np.ndarray]) -> dict[str, Any]:
        res: dict[str, Any] = {}
        for rv in (0.2, 0.4, 0.6, 0.8):
            lbl = f"{int(round(rv * 100))}%"
            m = np.isclose(ratios, rv)
            ys = y[m]
            res[lbl] = {
                "n_samples": int(m.sum()),
                "positive_rate": round(float(ys.mean()), 6),
                "models": {k: evaluate_full_metrics(ys, v[m]) for k, v in s_map.items()},
            }
        return res

    rees_st = _by_stage(y_r, r_r, rees_series)
    rr_st = _by_stage(y_rr, r_rr, rr_series)

    # Phase 14 full-schema 20%-80% validation references (distinct from direct checkpoint equivalence)
    p14_ps = json.loads((PROJECT_ROOT / "results" / "evaluation" / "phase14" / "prefix_stage_results.json").read_text(encoding="utf-8"))
    ref_p14 = {
        "rees46_125_stack_oof_lr": {s: p14_ps["rees46_by_stage"][s]["models"]["stack_oof_lr"] for s in ("20%", "40%", "60%", "80%")},
        "retailrocket_101_rr_stack_oof_lr": {s: p14_ps["retailrocket_by_stage"][s]["models"]["rr_stack_oof_lr"] for s in ("20%", "40%", "60%", "80%")},
    }

    out = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "rees46_by_stage": rees_st,
        "retailrocket_by_stage": rr_st,
        "phase14_full_schema_val_reference": ref_p14,
    }
    (out_dir / "prefix_stage_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
