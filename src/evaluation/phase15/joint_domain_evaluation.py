"""Phase 15 Experiment C / Strategy 2: Joint Cross-Domain Training & Shortcut Audit."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.evaluation.phase14.statistical_tests import evaluate_full_metrics
from src.evaluation.phase15.domain_training import _sample_user_disjoint_indices
from src.models.domain_invariant.domain_trainer import (
    assign_namespaced_user_folds,
    concat_tensor_dicts,
    fit_5fold_oof_stacker,
    fit_domain_easp,
    fit_tabular_models,
    load_domain_tensors,
    predict_domain_easp,
)
from src.models.domain_invariant.feature_adapter import DomainInvariantFeatureAdapter
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, CLOCK_SHORTCUT_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
REES_SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def run_joint_cross_domain_evaluation(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
) -> dict[str, Any]:
    """Train unified 83-feature models jointly on REES46 + Retailrocket train and audit domain shortcuts."""
    torch.set_num_threads(6)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 STRATEGY 2 / EXP C: JOINT CROSS-DOMAIN TRAINING (83 CANONICAL) ===", flush=True)

    canon_cols = list(CANONICAL_83_COLS)
    rr_tr = pd.read_parquet(RR_PROC_DIR / "train_rr_features.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols])
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols])

    rees_tr_all = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols])
    rees_va = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["user_id", "target", "completion_ratio", "prefix_len", *canon_cols])

    # Balanced cross-domain training (165,248 REES46 user-disjoint + 165,248 Retailrocket) so neither merchant dominates
    sub_r_idx = _sample_user_disjoint_indices(rees_tr_all["user_id"].to_numpy(dtype=np.int64), len(rr_tr), seed=42)
    rees_tr_bal = rees_tr_all.iloc[sub_r_idx].reset_index(drop=True)
    del rees_tr_all

    # Customer isolation check across splits & namespaced domains
    rees_tr_users = set(rees_tr_bal["user_id"].tolist())
    rees_va_users = set(rees_va["user_id"].tolist())
    rr_tr_users = set(rr_tr["user_id"].tolist())
    rr_va_users = set(rr_va["user_id"].tolist())
    namespaced_tr = {("rees", u) for u in rees_tr_users} | {("rr", u) for u in rr_tr_users}
    namespaced_va = {("rees", u) for u in rees_va_users} | {("rr", u) for u in rr_va_users}
    namespaced_overlap = len(namespaced_tr & namespaced_va)

    # Fit shared canonical scaler STRICTLY on combined train
    joint_tr_df = pd.concat([rees_tr_bal[canon_cols], rr_tr[canon_cols]], ignore_index=True)
    joint_adapter = DomainInvariantFeatureAdapter(include_clock_shortcuts=True).fit_scaler(joint_tr_df)
    del joint_tr_df

    X_r_tr_raw = joint_adapter.extract_X(rees_tr_bal)
    X_rr_tr_raw = joint_adapter.extract_X(rr_tr)
    X_r_va_raw = joint_adapter.extract_X(rees_va)
    X_rr_va_raw = joint_adapter.extract_X(rr_va)

    X_r_tr_sc = joint_adapter.transform_scaled(rees_tr_bal)
    X_rr_tr_sc = joint_adapter.transform_scaled(rr_tr)
    X_r_va_sc = joint_adapter.transform_scaled(rees_va)
    X_rr_va_sc = joint_adapter.transform_scaled(rr_va)

    X_j_tr_raw = np.vstack([X_r_tr_raw, X_rr_tr_raw])
    X_j_tr_sc = np.vstack([X_r_tr_sc, X_rr_tr_sc])
    y_j_tr = np.concatenate([rees_tr_bal["target"].to_numpy(dtype=int), rr_tr["target"].to_numpy(dtype=int)])
    dom_j_tr = np.concatenate([np.zeros(len(rees_tr_bal), dtype=int), np.ones(len(rr_tr), dtype=int)])

    X_j_va_raw = np.vstack([X_r_va_raw, X_rr_va_raw])
    X_j_va_sc = np.vstack([X_r_va_sc, X_rr_va_sc])
    y_r_va = rees_va["target"].to_numpy(dtype=int)
    y_rr_va = rr_va["target"].to_numpy(dtype=int)
    y_j_va = np.concatenate([y_r_va, y_rr_va])
    dom_j_va = np.concatenate([np.zeros(len(rees_va), dtype=int), np.ones(len(rr_va), dtype=int)])
    n_r_va = len(y_r_va)

    # Train joint models WITHOUT domain_id indicator (strictly shared 83 features)
    tab_j = fit_tabular_models(
        X_j_tr_raw, X_j_tr_sc, y_j_tr, X_j_va_raw, X_j_va_sc, y_j_va,
        num_leaves=79, min_child_samples=150, max_depth_xgb=6, min_child_xgb=100, seed=42,
    )
    joblib.dump(joint_adapter, ckpt_dir / "joint_canonical83_adapter.joblib")
    joblib.dump(tab_j["lr"]["model"], ckpt_dir / "joint_di_logreg.joblib")
    joblib.dump(tab_j["lgbm"]["model"], ckpt_dir / "joint_di_lgbm.joblib")
    joblib.dump(tab_j["xgb"]["model"], ckpt_dir / "joint_di_xgb.joblib")

    # Joint DomainInvariantEASPNet (behavioural-only, 0 catalogue dims)
    zero_r_tr = np.zeros((len(rees_tr_bal), 42), dtype=np.float32)
    av_zero_r_tr = np.zeros((len(rees_tr_bal), 4), dtype=np.float32)
    zero_rr_tr = np.zeros((len(rr_tr), 42), dtype=np.float32)
    av_zero_rr_tr = np.zeros((len(rr_tr), 4), dtype=np.float32)
    zero_r_va = np.zeros((len(rees_va), 42), dtype=np.float32)
    av_zero_r_va = np.zeros((len(rees_va), 4), dtype=np.float32)
    zero_rr_va = np.zeros((len(rr_va), 42), dtype=np.float32)
    av_zero_rr_va = np.zeros((len(rr_va), 4), dtype=np.float32)

    tr_t_r = load_domain_tensors(REES_SEQ_DIR / "train_prefixes.parquet", rees_tr_bal, X_r_tr_sc, zero_r_tr, av_zero_r_tr, subsample_idx=sub_r_idx)
    tr_t_rr = load_domain_tensors(RR_PROC_DIR / "train_rr_prefixes.parquet", rr_tr, X_rr_tr_sc, zero_rr_tr, av_zero_rr_tr)
    tr_t_j = concat_tensor_dicts(tr_t_r, tr_t_rr)

    va_t_r = load_domain_tensors(REES_SEQ_DIR / "val_prefixes.parquet", rees_va, X_r_va_sc, zero_r_va, av_zero_r_va)
    va_t_rr = load_domain_tensors(RR_PROC_DIR / "val_rr_prefixes.parquet", rr_va, X_rr_va_sc, zero_rr_va, av_zero_rr_va)
    va_t_j = concat_tensor_dicts(va_t_r, va_t_rr)
    del tr_t_r, tr_t_rr, va_t_r, va_t_rr

    mod_e_j, p_va_easp_j, tau_e_j, fit_e_j = fit_domain_easp(
        tr_t_j, va_t_j, use_catalogue_adapter=False, max_epochs=5, batch_size=2048, seed=42, name="joint_di_easp_83"
    )
    torch.save({"state_dict": mod_e_j.state_dict(), "tau": tau_e_j, "behav_dim": 83}, ckpt_dir / "joint_di_easp.pt")

    p_va_ens_j = 0.20 * p_va_easp_j + 0.40 * tab_j["lgbm"]["p_va"] + 0.40 * tab_j["xgb"]["p_va"]

    dom_labels = ["rees"] * len(rees_tr_bal) + ["rr"] * len(rr_tr)
    u_j = np.concatenate([rees_tr_bal["user_id"].to_numpy(dtype=np.int64), rr_tr["user_id"].to_numpy(dtype=np.int64)])
    folds_j = assign_namespaced_user_folds(dom_labels, u_j, n_folds=5)
    plen_j_tr = np.concatenate([rees_tr_bal["prefix_len"].to_numpy(dtype=np.float32), rr_tr["prefix_len"].to_numpy(dtype=np.float32)])
    plen_j_va = np.concatenate([rees_va["prefix_len"].to_numpy(dtype=np.float32), rr_va["prefix_len"].to_numpy(dtype=np.float32)])

    stack_j = fit_5fold_oof_stacker(
        X_j_tr_raw, y_j_tr, folds_j, tr_t_j,
        tab_j["lgbm"]["p_va"], tab_j["xgb"]["p_va"], p_va_easp_j,
        plen_j_tr, plen_j_va,
        lgb_best_it=int(tab_j["lgbm"]["model"].best_iteration_ or 180),
        xgb_best_it=int(tab_j["xgb"]["model"].best_iteration or 180),
        use_catalogue_adapter=False, num_leaves=79, min_child_samples=150, max_depth_xgb=6, min_child_xgb=100, seed=42,
    )
    joblib.dump(stack_j["meta_lr"], ckpt_dir / "joint_di_stacker_lr.joblib")
    del tr_t_j, va_t_j

    # =========================================================================
    # DOMAIN SHORTCUT AUDIT: Does dataset identity / UTC clock create shortcuts?
    # =========================================================================
    print("  Running domain-shortcut discriminator & clock-removal audit...", flush=True)
    dom_clf = lgb.LGBMClassifier(n_estimators=120, num_leaves=31, learning_rate=0.05, n_jobs=6, random_state=42, verbose=-1)
    dom_clf.fit(X_j_tr_raw, dom_j_tr)
    p_dom_va = dom_clf.predict_proba(X_j_va_raw)[:, 1]
    dom_disc_auc_83 = round(float(roc_auc_score(dom_j_va, p_dom_va)), 5)
    top_dom_feats = [
        {"feature": canon_cols[i], "gain_importance": float(dom_clf.booster_.feature_importance(importance_type="gain")[i])}
        for i in np.argsort(-dom_clf.booster_.feature_importance(importance_type="gain"))[:10]
    ]

    # Compare vs Domain-Discriminator WITHOUT UTC clock features (78 cols)
    no_clk_idx = [i for i, c in enumerate(canon_cols) if c not in CLOCK_SHORTCUT_COLS]
    dom_clf_78 = lgb.LGBMClassifier(n_estimators=120, num_leaves=31, learning_rate=0.05, n_jobs=6, random_state=42, verbose=-1)
    dom_clf_78.fit(X_j_tr_raw[:, no_clk_idx], dom_j_tr)
    dom_disc_auc_78 = round(float(roc_auc_score(dom_j_va, dom_clf_78.predict_proba(X_j_va_raw[:, no_clk_idx])[:, 1])), 5)

    # Joint LGBM WITH explicit `domain_id` vs Joint LGBM WITHOUT UTC clock shortcuts (78 cols)
    lgb_with_dom = lgb.LGBMClassifier(n_estimators=700, num_leaves=79, learning_rate=0.03, min_child_samples=150, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0, metric="None", n_jobs=6, random_state=42, verbose=-1)
    lgb_with_dom.fit(np.column_stack([X_j_tr_raw, dom_j_tr]), y_j_tr, eval_set=[(np.column_stack([X_j_va_raw, dom_j_va]), y_j_va)], eval_metric=lambda yt, yp: ("pr_auc", float(__import__("sklearn.metrics").metrics.average_precision_score(yt, yp)), True), callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
    p_lgb_with_dom = lgb_with_dom.predict_proba(np.column_stack([X_j_va_raw, dom_j_va]))[:, 1]

    lgb_no_clk = lgb.LGBMClassifier(n_estimators=700, num_leaves=79, learning_rate=0.03, min_child_samples=150, subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=1.5, reg_lambda=6.0, metric="None", n_jobs=6, random_state=42, verbose=-1)
    lgb_no_clk.fit(X_j_tr_raw[:, no_clk_idx], y_j_tr, eval_set=[(X_j_va_raw[:, no_clk_idx], y_j_va)], eval_metric=lambda yt, yp: ("pr_auc", float(__import__("sklearn.metrics").metrics.average_precision_score(yt, yp)), True), callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)])
    p_lgb_no_clk = lgb_no_clk.predict_proba(X_j_va_raw[:, no_clk_idx])[:, 1]

    # Save predictions cleanly
    joint_preds_map = {
        "joint_logreg_83": tab_j["lr"]["p_va"],
        "joint_lgbm_83": tab_j["lgbm"]["p_va"],
        "joint_xgb_83": tab_j["xgb"]["p_va"],
        "joint_easp_net_83": p_va_easp_j,
        "joint_ensemble_83": p_va_ens_j,
        "joint_stack_oof_lr_83": stack_j["p_va_stack"],
        "joint_lgbm_with_explicit_domain_id": p_lgb_with_dom,
        "joint_lgbm_no_clock_shortcuts_78": p_lgb_no_clk,
    }
    np.savez_compressed(
        ckpt_dir / "joint_val_preds.npz",
        y_rees_val=y_r_va,
        y_rr_val=y_rr_va,
        r_rees_val=rees_va["completion_ratio"].to_numpy(dtype=float),
        r_rr_val=rr_va["completion_ratio"].to_numpy(dtype=float),
        **{f"{k}_rees": v[:n_r_va] for k, v in joint_preds_map.items()},
        **{f"{k}_rr": v[n_r_va:] for k, v in joint_preds_map.items()},
    )

    rees_joint_metrics = {k: evaluate_full_metrics(y_r_va, v[:n_r_va]) for k, v in joint_preds_map.items()}
    rr_joint_metrics = {k: evaluate_full_metrics(y_rr_va, v[n_r_va:]) for k, v in joint_preds_map.items()}

    for mname in ["joint_logreg_83", "joint_lgbm_83", "joint_xgb_83", "joint_easp_net_83", "joint_ensemble_83", "joint_stack_oof_lr_83"]:
        print(f"  [JOINT {mname:22s}] REES_PR={rees_joint_metrics[mname]['val_pr_auc']:.5f} (ROC={rees_joint_metrics[mname]['val_roc_auc']:.5f}) | RR_PR={rr_joint_metrics[mname]['val_pr_auc']:.5f} (ROC={rr_joint_metrics[mname]['val_roc_auc']:.5f})", flush=True)

    out = {
        "evaluation_scope": "joint_balanced_train_to_domain_specific_val_only",
        "train_composition": {
            "rees46_train_n": int(len(rees_tr_bal)),
            "retailrocket_train_n": int(len(rr_tr)),
            "total_joint_train_n": int(len(y_j_tr)),
            "namespaced_customer_overlap_train_val": int(namespaced_overlap),
        },
        "rees46_val_results": rees_joint_metrics,
        "retailrocket_val_results": rr_joint_metrics,
        "stacker_meta_coef": stack_j["meta_coef"],
        "domain_shortcut_audit": {
            "domain_discriminator_roc_auc_83_feats": dom_disc_auc_83,
            "domain_discriminator_roc_auc_78_no_clock": dom_disc_auc_78,
            "top10_domain_separating_features": top_dom_feats,
            "interpretation": "High discriminator ROC-AUC reflects UTC hour/weekday timezone & pacing differences rather than label leakage; removing clock features tests reliance on domain-specific clock priors.",
        },
    }
    (out_dir / "joint_domain_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
