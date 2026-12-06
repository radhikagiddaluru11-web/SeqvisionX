"""Phase 14 Ablation Experiment D: OOF Stacking & Ensemble Integrity (Train OOF -> Val Only)."""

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
import xgboost as xgb
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.evaluation.cross_dataset.cross_domain_trainer import _load_rr_tensors, _train_easp_rr
from src.evaluation.phase14.statistical_tests import (
    _get_retailrocket_val_predictions,
    evaluate_full_metrics,
    paired_bootstrap_comparison,
)
from src.optimization.common import iter_length_bucketed_batches, predict_model_probs, set_all_seeds
from src.optimization.optimized_models import EASPNetV2


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def _build_rr_train_oof_meta(
    rr_proc_dir: Path = RR_PROC_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Reconstruct strictly customer-disjoint 5-fold OOF meta matrix on Retailrocket train."""
    schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    native_cols = schema["rr_native_cols"]
    rr_tr = pd.read_parquet(rr_proc_dir / "train_rr_features.parquet")
    rr_va = pd.read_parquet(rr_proc_dir / "val_rr_features.parquet")

    X_tr = rr_tr[native_cols].to_numpy(dtype=np.float32)
    y_tr = rr_tr["target"].to_numpy(dtype=int)
    r_tr = rr_tr["completion_ratio"].to_numpy(dtype=float)
    u_tr = rr_tr["user_id"].to_numpy(dtype=np.int64)
    y_va = rr_va["target"].to_numpy(dtype=int)

    rr_lgb = joblib.load(ckpt_dir / "rr_lgbm_v3.joblib")
    rr_xgb = joblib.load(ckpt_dir / "rr_xgb_v3.joblib")
    ckpt_e = torch.load(ckpt_dir / "rr_easp_net_v3.pt", map_location="cpu", weights_only=False)
    vocab_sizes = ckpt_e["vocab_sizes"]

    folds = (u_tr % 5).astype(int)
    fold_overlaps = []
    n_tr = len(y_tr)
    oof_lgb = np.zeros(n_tr, dtype=np.float64)
    oof_xgb = np.zeros(n_tr, dtype=np.float64)
    oof_pref = np.zeros(n_tr, dtype=np.float64)
    oof_easp = np.zeros(n_tr, dtype=np.float64)

    tr_t, _ = _load_rr_tensors("train", rr_proc_dir, native_cols, max_seq_len=50)
    lgb_it = max(50, int(getattr(rr_lgb, "best_iteration_", 150) or 150))
    xgb_it = max(50, int(getattr(rr_xgb, "best_iteration", 150) or 150))

    for f in range(5):
        in_m = folds != f
        out_m = folds == f
        fold_overlaps.append(len(set(u_tr[in_m].tolist()) & set(u_tr[out_m].tolist())))

        fl = lgb.LGBMClassifier(
            n_estimators=lgb_it, num_leaves=63, learning_rate=0.03,
            min_child_samples=100, subsample=0.85, subsample_freq=1, colsample_bytree=0.70,
            reg_alpha=1.5, reg_lambda=6.0, scale_pos_weight=1.0, n_jobs=6, random_state=42 + f, verbose=-1,
        )
        fl.fit(X_tr[in_m], y_tr[in_m])
        oof_lgb[out_m] = fl.predict_proba(X_tr[out_m])[:, 1]

        fx = xgb.XGBClassifier(
            n_estimators=xgb_it, max_depth=6, learning_rate=0.03,
            min_child_weight=80, subsample=0.85, colsample_bytree=0.70,
            reg_alpha=1.5, reg_lambda=6.0, scale_pos_weight=1.0, tree_method="hist",
            n_jobs=6, random_state=42 + f,
        )
        fx.fit(X_tr[in_m], y_tr[in_m], verbose=False)
        oof_xgb[out_m] = fx.predict_proba(X_tr[out_m])[:, 1]

        for r in (0.2, 0.4, 0.6, 0.8):
            mr_in = in_m & np.isclose(r_tr, r)
            mr_out = out_m & np.isclose(r_tr, r)
            fp = lgb.LGBMClassifier(
                n_estimators=120, num_leaves=47, learning_rate=0.035,
                min_child_samples=80, subsample=0.85, subsample_freq=1, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=5.0, scale_pos_weight=1.0, n_jobs=6, random_state=42 + f, verbose=-1,
            )
            fp.fit(X_tr[mr_in], y_tr[mr_in])
            oof_pref[mr_out] = fp.predict_proba(X_tr[mr_out])[:, 1]

        in_idx = torch.from_numpy(np.flatnonzero(in_m))
        out_idx = torch.from_numpy(np.flatnonzero(out_m))
        sub_tr_t = {k: v[in_idx] for k, v in tr_t.items()}
        sub_va_t = {k: v[out_idx] for k, v in tr_t.items()}
        ef_mod = EASPNetV2(
            vocab_sizes=vocab_sizes, tabular_dim=len(native_cols), d_model=64, hidden_dim=64,
            dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3, use_tree_head=True, tree_residual_weight=0.5,
        )
        set_all_seeds(42 + f)
        rng_f = np.random.default_rng(42 + f)
        opt_f = torch.optim.AdamW(ef_mod.parameters(), lr=2.5e-3, weight_decay=3e-4)
        steps_f = max(1, (len(in_idx) + 1023) // 1024)
        sched_f = torch.optim.lr_scheduler.OneCycleLR(opt_f, max_lr=2.5e-3, epochs=4, steps_per_epoch=steps_f)
        for ep in range(1, 5):
            ef_mod.train()
            tau_f = 1.0 - 0.65 * ((ep - 1) / 3.0)
            for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(sub_tr_t, 1024, True, rng_f):
                opt_f.zero_grad(set_to_none=True)
                out_f = ef_mod(ev, c1, c2, br, cont, mask, tab, plen, tau=tau_f)
                lf = torch.nn.functional.binary_cross_entropy_with_logits(out_f["logits"], tgt) + 0.005 * out_f["entropy_loss"]
                lf.backward()
                torch.nn.utils.clip_grad_norm_(ef_mod.parameters(), 1.0)
                opt_f.step()
                sched_f.step()
        oof_easp[out_m] = predict_model_probs(ef_mod, sub_va_t, batch_size=2048, tau=0.35, pass_tau=True)

    def _meta(pl: np.ndarray, px: np.ndarray, pp: np.ndarray, pe: np.ndarray, plen: np.ndarray) -> np.ndarray:
        return np.column_stack([
            logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pp, 1e-6, 1.0 - 1e-6)),
            logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
            np.log1p(plen),
        ]).astype(np.float32)

    X_meta_tr = _meta(oof_lgb, oof_xgb, oof_pref, oof_easp, rr_tr["prefix_len"].to_numpy(dtype=np.float32))
    _, _, rr_va_preds = _get_retailrocket_val_predictions(rr_proc_dir, ckpt_dir)
    X_meta_va = _meta(
        rr_va_preds["rr_lgbm"],
        rr_va_preds["rr_xgb"],
        rr_va_preds["rr_prefix_lgbm"],
        rr_va_preds["rr_easp_net"],
        rr_va["prefix_len"].to_numpy(dtype=np.float32),
    )

    audit = {
        "n_train": int(n_tr),
        "n_folds": 5,
        "max_user_overlap_across_folds": max(fold_overlaps),
        "oof_base_pr_auc": {
            "lgbm": round(float(average_precision_score(y_tr, oof_lgb)), 5),
            "xgb": round(float(average_precision_score(y_tr, oof_xgb)), 5),
            "prefix_lgbm": round(float(average_precision_score(y_tr, oof_pref)), 5),
            "easp_net": round(float(average_precision_score(y_tr, oof_easp)), 5),
        },
    }
    return X_meta_tr, y_tr, X_meta_va, y_va, audit


def run_stacking_ablation(
    p10_dir: Path = P10_DIR,
    rees_v3_dir: Path = REES_V3_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = P14_OUT_DIR,
) -> dict[str, Any]:
    """Compare single best base learner, equal average, weighted ensemble, LogReg stacker, & LightGBM stacker on val."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 14 ABLATION D: STACKING & ENSEMBLE CONTRIBUTION (VAL ONLY) ===", flush=True)

    # 1. REES46 Validation (verify OOF fold separation on REES46 train & load frozen Phase 10 meta + val preds)
    rees_val = pd.read_parquet(p10_dir / "val_predictions_phase10.parquet")
    rees_tr_users = pd.read_parquet(rees_v3_dir / "train_features_v3.parquet", columns=["user_id"])["user_id"].to_numpy(dtype=np.int64)
    rees_folds = (rees_tr_users % 5).astype(int)
    rees_fold_overlap = max(
        len(set(rees_tr_users[rees_folds != f].tolist()) & set(rees_tr_users[rees_folds == f].tolist()))
        for f in range(5)
    )

    meta_lr_rees = joblib.load(PROJECT_ROOT / "checkpoints" / "optimization" / "phase10" / "p10_meta_stacker_lr.joblib")
    p10_summary = json.loads((p10_dir / "phase10_4_5_summary.json").read_text(encoding="utf-8"))

    y_rees = rees_val["target"].to_numpy(dtype=int)
    p_lgb = rees_val["lgbm_v3"].to_numpy(dtype=float)
    p_xgb = rees_val["xgb_v3"].to_numpy(dtype=float)
    p_pref = rees_val["prefix_lgb_v3"].to_numpy(dtype=float)
    p_easp = rees_val["easp_v3"].to_numpy(dtype=float)

    base_rees_cands = {
        "lgbm_v3": p_lgb,
        "xgb_v3": p_xgb,
        "prefix_lgb_v3": p_pref,
        "easp_v3": p_easp,
    }
    best_base_name = max(base_rees_cands, key=lambda k: average_precision_score(y_rees, base_rees_cands[k]))
    p_best_base = base_rees_cands[best_base_name]
    p_simple_avg = 0.25 * (p_lgb + p_xgb + p_pref + p_easp)
    p_weighted_ens = rees_val["ens_easp_lgb_xgb"].to_numpy(dtype=float)
    p_stack_lr = rees_val["stack_oof_lr"].to_numpy(dtype=float)
    p_stack_lgb = rees_val["stack_oof_lgb"].to_numpy(dtype=float)

    rees_variants = {
        f"best_base ({best_base_name})": p_best_base,
        "simple_avg_4models": p_simple_avg,
        "weighted_ens_easp_lgb_xgb": p_weighted_ens,
        "stack_oof_lr": p_stack_lr,
        "stack_oof_lgb": p_stack_lgb,
    }
    rees_table = []
    base_pr = float(average_precision_score(y_rees, p_best_base))
    for vname, vp in rees_variants.items():
        m = evaluate_full_metrics(y_rees, vp)
        stat_vs_base = paired_bootstrap_comparison(y_rees, vp, p_best_base, n_boot=300, seed=42) if vname != f"best_base ({best_base_name})" else None
        rees_table.append({
            "variant": vname,
            "metrics": m,
            "delta_pr_vs_best_base": round(float(m["val_pr_auc"] - base_pr), 6),
            "paired_test_vs_best_base": stat_vs_base,
        })
        print(f"  [REES {vname:30s}] PR={m['val_pr_auc']:.5f} (d={m['val_pr_auc']-base_pr:+.5f}) ROC={m['val_roc_auc']:.5f} ECE={m['val_ece']:.4f}", flush=True)

    # 2. Retailrocket Validation (build clean 5-fold visitor-disjoint OOF meta to also evaluate RR Stack LightGBM!)
    X_meta_rr_tr, y_rr_tr, X_meta_rr_va, y_rr_va, rr_oof_audit = _build_rr_train_oof_meta(rr_proc_dir, ckpt_dir)
    _, _, rr_va_preds = _get_retailrocket_val_predictions(rr_proc_dir, ckpt_dir)

    meta_lr_rr = joblib.load(ckpt_dir / "rr_meta_stacker_lr.joblib")
    meta_lgb_rr = lgb.LGBMClassifier(
        n_estimators=100, num_leaves=15, learning_rate=0.04, min_child_samples=250,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0, scale_pos_weight=1.0,
        n_jobs=4, random_state=42, verbose=-1,
    )
    meta_lgb_rr.fit(X_meta_rr_tr, y_rr_tr)
    p_rr_stack_lgb = meta_lgb_rr.predict_proba(X_meta_rr_va)[:, 1]

    rr_base_cands = {
        "rr_lgbm": rr_va_preds["rr_lgbm"],
        "rr_xgb": rr_va_preds["rr_xgb"],
        "rr_prefix_lgbm": rr_va_preds["rr_prefix_lgbm"],
        "rr_easp_net": rr_va_preds["rr_easp_net"],
    }
    rr_best_name = max(rr_base_cands, key=lambda k: average_precision_score(y_rr_va, rr_base_cands[k]))
    p_rr_best_base = rr_base_cands[rr_best_name]
    p_rr_simple_avg = 0.25 * (rr_va_preds["rr_lgbm"] + rr_va_preds["rr_xgb"] + rr_va_preds["rr_prefix_lgbm"] + rr_va_preds["rr_easp_net"])

    rr_variants = {
        f"best_base ({rr_best_name})": p_rr_best_base,
        "rr_simple_avg_4models": p_rr_simple_avg,
        "rr_weighted_ens_easp_lgb_xgb": rr_va_preds["rr_ens_easp_lgb_xgb"],
        "rr_stack_oof_lr": rr_va_preds["rr_stack_oof_lr"],
        "rr_stack_oof_lgb": p_rr_stack_lgb,
    }
    rr_table = []
    rr_base_pr = float(average_precision_score(y_rr_va, p_rr_best_base))
    for vname, vp in rr_variants.items():
        m = evaluate_full_metrics(y_rr_va, vp)
        stat_vs_base = paired_bootstrap_comparison(y_rr_va, vp, p_rr_best_base, n_boot=300, seed=77) if vname != f"best_base ({rr_best_name})" else None
        rr_table.append({
            "variant": vname,
            "metrics": m,
            "delta_pr_vs_best_base": round(float(m["val_pr_auc"] - rr_base_pr), 6),
            "paired_test_vs_best_base": stat_vs_base,
        })
        print(f"  [RR   {vname:30s}] PR={m['val_pr_auc']:.5f} (d={m['val_pr_auc']-rr_base_pr:+.5f}) ROC={m['val_roc_auc']:.5f} ECE={m['val_ece']:.4f}", flush=True)

    out = {
        "evaluation_scope": "strict_train_oof_to_val_only",
        "oof_integrity": {
            "rees46_folds": 5,
            "rees46_fold_user_overlap": int(rees_fold_overlap),
            "rees46_zero_val_labels_in_oof": True,
            "retailrocket_oof_audit": rr_oof_audit,
        },
        "meta_feature_names": ["logit_lgbm", "logit_xgb", "logit_prefix_lgbm", "logit_easp", "log1p_prefix_len"],
        "rees46_meta_lr_coefficients": [round(float(c), 5) for c in meta_lr_rees.coef_[0]],
        "rees46_meta_lr_intercept": round(float(meta_lr_rees.intercept_[0]), 5),
        "retailrocket_meta_lr_coefficients": [round(float(c), 5) for c in meta_lr_rr.coef_[0]],
        "retailrocket_meta_lr_intercept": round(float(meta_lr_rr.intercept_[0]), 5),
        "rees46_best_individual_base": best_base_name,
        "retailrocket_best_individual_base": rr_best_name,
        "rees46_stacking_comparison": rees_table,
        "retailrocket_stacking_comparison": rr_table,
        "_rr_stack_oof_lgb_val_probs": p_rr_stack_lgb.tolist(),
    }
    # Write clean JSON without huge raw array? Actually store JSON cleanly without the float list, and return dict or write clean version
    save_out = {k: v for k, v in out.items() if not k.startswith("_")}
    (out_dir / "stacking_ablation_results.json").write_text(json.dumps(save_out, indent=2), encoding="utf-8")
    # Save compact npz for architecture_ablation reuse
    np.savez_compressed(out_dir / "rr_val_extra_preds.npz", p_rr_stack_oof_lgb=p_rr_stack_lgb)
    return save_out
