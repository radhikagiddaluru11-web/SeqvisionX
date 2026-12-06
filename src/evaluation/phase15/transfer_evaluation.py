"""Phase 15 Experiments A & B: Cross-Domain Zero-Shot Transfer on Canonical 83 Features (Val Only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.special import logit

from src.evaluation.phase14.statistical_tests import evaluate_full_metrics
from src.models.domain_invariant.domain_invariant_model import DomainInvariantEASPNet
from src.models.domain_invariant.domain_trainer import load_domain_tensors, predict_domain_easp
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, CLOCK_SHORTCUT_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
REES_SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def _load_easp(ckpt_path: Path) -> tuple[DomainInvariantEASPNet, float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod = DomainInvariantEASPNet(
        behav_dim=int(ckpt.get("behav_dim", 83)),
        cat_dim=42, d_model=64, hidden_dim=64, dropout=0.20, max_seq_len=50,
        bottleneck_dim=24, num_trees=4, tree_depth=3, use_catalogue_adapter=False,
    )
    mod.load_state_dict(ckpt["state_dict"])
    return mod, float(ckpt.get("tau", 0.35))


def _stack_probs(meta_lr, pl: np.ndarray, px: np.ndarray, pe: np.ndarray, plen: np.ndarray) -> np.ndarray:
    X_m = np.column_stack([
        logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
        logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
        np.log1p(plen),
    ]).astype(np.float32)
    return meta_lr.predict_proba(X_m)[:, 1]


def run_transfer_evaluation(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
) -> dict[str, Any]:
    """Run strictly zero-shot bidirectional cross-domain transfer across all 6 canonical 83-feature models."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 EXP A & B: CANONICAL 83-FEATURE CROSS-DOMAIN ZERO-SHOT TRANSFER ===", flush=True)

    canon_cols = list(CANONICAL_83_COLS)
    rees_va = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", "completion_ratio", "prefix_len", *canon_cols])
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["target", "completion_ratio", "prefix_len", *canon_cols])

    y_r_va = rees_va["target"].to_numpy(dtype=int)
    y_rr_va = rr_va["target"].to_numpy(dtype=int)

    # Experiment A: Trained on REES46 -> Zero-Shot on Retailrocket Validation (zero target adaptation)
    ad_r = joblib.load(ckpt_dir / "rees_canonical83_adapter.joblib")
    lr_r = joblib.load(ckpt_dir / "rees_di_logreg.joblib")
    lgb_r = joblib.load(ckpt_dir / "rees_di_lgbm.joblib")
    xgb_r = joblib.load(ckpt_dir / "rees_di_xgb.joblib")
    st_r = joblib.load(ckpt_dir / "rees_di_stacker_lr.joblib")
    easp_r, tau_r = _load_easp(ckpt_dir / "rees_di_easp.pt")

    X_rr_raw = ad_r.extract_X(rr_va)
    X_rr_sc_by_r = ad_r.transform_scaled(rr_va)
    va_t_rr_by_r = load_domain_tensors(
        RR_PROC_DIR / "val_rr_prefixes.parquet", rr_va, X_rr_sc_by_r,
        np.zeros((len(rr_va), 42), dtype=np.float32), np.zeros((len(rr_va), 4), dtype=np.float32),
    )
    p_a_lr = lr_r.predict_proba(X_rr_sc_by_r)[:, 1]
    p_a_lgb = lgb_r.predict_proba(X_rr_raw)[:, 1]
    p_a_xgb = xgb_r.predict_proba(X_rr_raw)[:, 1]
    p_a_easp = predict_domain_easp(easp_r, va_t_rr_by_r, batch_size=2048, tau=tau_r)
    p_a_ens = 0.20 * p_a_easp + 0.40 * p_a_lgb + 0.40 * p_a_xgb
    p_a_stack = _stack_probs(st_r, p_a_lgb, p_a_xgb, p_a_easp, rr_va["prefix_len"].to_numpy(dtype=np.float32))
    del va_t_rr_by_r

    # Experiment B: Trained on Retailrocket -> Zero-Shot on REES46 Validation (zero target adaptation)
    ad_rr = joblib.load(ckpt_dir / "rr_canonical83_adapter.joblib")
    lr_rr = joblib.load(ckpt_dir / "rr_di_logreg.joblib")
    lgb_rr = joblib.load(ckpt_dir / "rr_di_lgbm.joblib")
    xgb_rr = joblib.load(ckpt_dir / "rr_di_xgb.joblib")
    st_rr = joblib.load(ckpt_dir / "rr_di_stacker_lr.joblib")
    easp_rr, tau_rr = _load_easp(ckpt_dir / "rr_di_easp.pt")

    X_r_raw = ad_rr.extract_X(rees_va)
    X_r_sc_by_rr = ad_rr.transform_scaled(rees_va)
    va_t_r_by_rr = load_domain_tensors(
        REES_SEQ_DIR / "val_prefixes.parquet", rees_va, X_r_sc_by_rr,
        np.zeros((len(rees_va), 42), dtype=np.float32), np.zeros((len(rees_va), 4), dtype=np.float32),
    )
    p_b_lr = lr_rr.predict_proba(X_r_sc_by_rr)[:, 1]
    p_b_lgb = lgb_rr.predict_proba(X_r_raw)[:, 1]
    p_b_xgb = xgb_rr.predict_proba(X_r_raw)[:, 1]
    p_b_easp = predict_domain_easp(easp_rr, va_t_r_by_rr, batch_size=4096, tau=tau_rr)
    p_b_ens = 0.20 * p_b_easp + 0.40 * p_b_lgb + 0.40 * p_b_xgb
    p_b_stack = _stack_probs(st_rr, p_b_lgb, p_b_xgb, p_b_easp, rees_va["prefix_len"].to_numpy(dtype=np.float32))
    del va_t_r_by_rr

    # Sensitivity Check: Zero-Shot LightGBM WITHOUT UTC Clock Shortcut Features (78 pure cadence/funnel features)
    no_clk_cols = [c for c in canon_cols if c not in CLOCK_SHORTCUT_COLS]
    rees_tr = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=["target", *no_clk_cols])
    rr_tr = pd.read_parquet(RR_PROC_DIR / "train_rr_features.parquet", columns=["target", *no_clk_cols])

    clf_r78 = lgb.LGBMClassifier(n_estimators=700, num_leaves=95, learning_rate=0.03, min_child_samples=180, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0, n_jobs=6, random_state=42, verbose=-1)
    clf_r78.fit(rees_tr[no_clk_cols].to_numpy(dtype=np.float32), rees_tr["target"].to_numpy(dtype=int), eval_set=[(rees_va[no_clk_cols].to_numpy(dtype=np.float32), y_r_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    p_a_lgb78 = clf_r78.predict_proba(rr_va[no_clk_cols].to_numpy(dtype=np.float32))[:, 1]

    clf_rr78 = lgb.LGBMClassifier(n_estimators=700, num_leaves=63, learning_rate=0.03, min_child_samples=100, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0, n_jobs=6, random_state=42, verbose=-1)
    clf_rr78.fit(rr_tr[no_clk_cols].to_numpy(dtype=np.float32), rr_tr["target"].to_numpy(dtype=int), eval_set=[(rr_va[no_clk_cols].to_numpy(dtype=np.float32), y_rr_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    p_b_lgb78 = clf_rr78.predict_proba(rees_va[no_clk_cols].to_numpy(dtype=np.float32))[:, 1]

    np.savez_compressed(
        ckpt_dir / "transfer_val_preds.npz",
        y_rr_val=y_rr_va, y_rees_val=y_r_va,
        p_a_lr=p_a_lr, p_a_lgb=p_a_lgb, p_a_xgb=p_a_xgb, p_a_easp=p_a_easp, p_a_ens=p_a_ens, p_a_stack=p_a_stack, p_a_lgb78=p_a_lgb78,
        p_b_lr=p_b_lr, p_b_lgb=p_b_lgb, p_b_xgb=p_b_xgb, p_b_easp=p_b_easp, p_b_ens=p_b_ens, p_b_stack=p_b_stack, p_b_lgb78=p_b_lgb78,
    )

    exp_a = {
        "di_logreg_83": evaluate_full_metrics(y_rr_va, p_a_lr),
        "di_lgbm_83": evaluate_full_metrics(y_rr_va, p_a_lgb),
        "di_xgb_83": evaluate_full_metrics(y_rr_va, p_a_xgb),
        "di_easp_net_83": evaluate_full_metrics(y_rr_va, p_a_easp),
        "di_ensemble_83": evaluate_full_metrics(y_rr_va, p_a_ens),
        "di_stack_oof_lr_83": evaluate_full_metrics(y_rr_va, p_a_stack),
        "di_lgbm_78_no_clock_shortcuts": evaluate_full_metrics(y_rr_va, p_a_lgb78),
    }
    exp_b = {
        "di_logreg_83": evaluate_full_metrics(y_r_va, p_b_lr),
        "di_lgbm_83": evaluate_full_metrics(y_r_va, p_b_lgb),
        "di_xgb_83": evaluate_full_metrics(y_r_va, p_b_xgb),
        "di_easp_net_83": evaluate_full_metrics(y_r_va, p_b_easp),
        "di_ensemble_83": evaluate_full_metrics(y_r_va, p_b_ens),
        "di_stack_oof_lr_83": evaluate_full_metrics(y_r_va, p_b_stack),
        "di_lgbm_78_no_clock_shortcuts": evaluate_full_metrics(y_r_va, p_b_lgb78),
    }
    for k in ("di_logreg_83", "di_lgbm_83", "di_easp_net_83", "di_stack_oof_lr_83", "di_lgbm_78_no_clock_shortcuts"):
        print(f"  [EXP A REES->RR {k:28s}] PR={exp_a[k]['val_pr_auc']:.5f} ROC={exp_a[k]['val_roc_auc']:.5f} ECE={exp_a[k]['val_ece']:.4f}", flush=True)
        print(f"  [EXP B RR->REES {k:28s}] PR={exp_b[k]['val_pr_auc']:.5f} ROC={exp_b[k]['val_roc_auc']:.5f} ECE={exp_b[k]['val_ece']:.4f}", flush=True)

    out = {
        "evaluation_scope": "strict_zeroshot_cross_domain_validation_only_zero_test_access",
        "experiment_a_rees46_to_retailrocket_zeroshot": exp_a,
        "experiment_b_retailrocket_to_rees46_zeroshot": exp_b,
    }
    (out_dir / "transfer_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
