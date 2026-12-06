"""Phases 5, 6, 7 & 8: Full-Train Optimized Checkpoints, Val Threshold Calibration, Prefix & Untouched Test Evaluation."""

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
from scipy.special import expit, logit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

from src.optimization.common import (
    OPT_CKPT_DIR,
    OPT_FEAT_DIR,
    OPT_RESULTS_DIR,
    append_experiment_registry,
    compute_ece,
    evaluate_val_comprehensive,
    load_v2_sequence_tensors,
    predict_model_probs,
    run_torch_training_experiment,
)
from src.optimization.optimized_models import EASPNetV2, OptGRU
from src.optimization.phase2_features import build_raw_v2_split, fit_and_apply_priors


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _full_eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, fp + tn))
    has_both = len(np.unique(y_true)) == 2
    return {
        "n_samples": int(len(y_true)),
        "n_positives": int(y_true.sum()),
        "positive_rate": round(float(y_true.mean()), 6),
        "threshold": round(float(threshold), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "purchase_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "fpr": round(fpr, 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)) if has_both else 0.0, 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)) if has_both else 0.0, 6),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 6),
        "ece": compute_ece(y_true, y_prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _prefix_breakdown(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ratios: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in sorted(np.unique(ratios).tolist()):
        m = ratios == r
        out[f"{int(round(r * 100))}%"] = _full_eval_metrics(y_true[m], y_prob[m], threshold)
    return out


def _threshold_sweep_table(y_val: np.ndarray, p_val: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for th in [0.15, 0.20, 0.25, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        m = _full_eval_metrics(y_val, p_val, th)
        rows.append({
            "threshold": th,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "fpr": m["fpr"],
            "f1": m["f1"],
            "tp": m["tp"],
            "fp": m["fp"],
        })
    return rows


def _ensure_frozen_test_v2_features(all_v2_cols: list[str]) -> None:
    """Build test_clean and test_outage causal v2 features ONLY using frozen train priors & scaler."""
    if (OPT_FEAT_DIR / "test_clean_features_v2_scaled.parquet").exists() and (
        OPT_FEAT_DIR / "test_outage_features_v2_scaled.parquet"
    ).exists():
        print("  Frozen test_clean & test_outage v2 feature matrices already prepared.", flush=True)
        return

    print("  Transforming untouched test_clean & test_outage using frozen train priors & scaler...", flush=True)
    prior_art = joblib.load(OPT_CKPT_DIR / "train_categorical_priors.joblib")
    scaler_v2 = joblib.load(OPT_CKPT_DIR / "tabular_scaler_v2.joblib")
    gmean = float(prior_art["global_mean"])
    maps = prior_art["maps"]

    for sname in ("test_clean", "test_outage"):
        raw_df = build_raw_v2_split(sname)
        combo_s = (
            raw_df["last_cat_l1_id"].to_numpy(dtype=np.int64) * 10
            + raw_df["last_event_is_cart"].to_numpy(dtype=np.int64)
        )
        s_keys = {
            "prior_cat_l1_last": raw_df["last_cat_l1_id"].to_numpy(dtype=np.int64),
            "prior_cat_l1_dom": raw_df["dom_cat_l1_id"].to_numpy(dtype=np.int64),
            "prior_cat_l2_last": raw_df["last_cat_l2_id"].to_numpy(dtype=np.int64),
            "prior_brand_last": raw_df["last_brand_id"].to_numpy(dtype=np.int64),
            "prior_event_combo_last": combo_s,
        }
        for pname, k_arr in s_keys.items():
            pmap = maps[pname]
            raw_df[pname] = np.array([pmap.get(int(k), gmean) for k in k_arr], dtype=np.float32)

        assert int(raw_df[all_v2_cols].isna().sum().sum()) == 0
        raw_df.to_parquet(OPT_FEAT_DIR / f"{sname}_features_v2.parquet", index=False)

        X_s = np.clip(scaler_v2.transform(raw_df[all_v2_cols].to_numpy(dtype=np.float32)), -20.0, 20.0).astype(np.float32)
        sdf = pd.DataFrame(X_s, columns=all_v2_cols)
        sdf["target"] = raw_df["target"].to_numpy(dtype=np.int64)
        sdf["completion_ratio"] = raw_df["completion_ratio"].to_numpy(dtype=np.float64)
        sdf.to_parquet(OPT_FEAT_DIR / f"{sname}_features_v2_scaled.parquet", index=False)


def run_phases_5_to_8() -> dict[str, Any]:
    torch.set_num_threads(6)
    OPT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OPT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    schema = json.loads((OPT_CKPT_DIR / "feature_schema_v2.json").read_text(encoding="utf-8"))
    all_v2_cols = schema["all_v2_cols"]
    feat_cols = schema["selected_feature_cols"]  # F3_expanded_nonredundant (89 features)
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    # 1. Determine winning Phase 3/4 training hyperparameters strictly from val
    p3 = json.loads((OPT_RESULTS_DIR / "phase3_results.json").read_text(encoding="utf-8"))["v2_results"]
    cal_candidates = [r for r in p3 if "posw=1.0,focal_g=0.0" in r["loss_config"]]
    best_p3 = max(cal_candidates, key=lambda r: r["val_pr_auc"])
    hp_dict = dict(item.split("=") for item in best_p3["hyperparams"].split(","))
    lr = float(hp_dict.get("lr", 3e-3))
    bs = int(hp_dict.get("bs", 2048))
    wd = float(hp_dict.get("wd", 3e-4))
    sched = str(hp_dict.get("sched", "onecycle"))

    print("=== FULL-TRAIN RETRAINING OF FINAL CANDIDATE MODELS (480k TRAIN -> 160k VAL) ===", flush=True)
    tr_full, _ = load_v2_sequence_tensors("train", feat_cols, max_seq_len=50, subsample_n=None, seed=42)
    va_full, va_meta = load_v2_sequence_tensors("val", feat_cols, max_seq_len=50, subsample_n=None, seed=42)

    # A. Full OptEASPNetV2 (TreeSkip)
    opt_easp = EASPNetV2(
        vocab_sizes=vocab_sizes,
        tabular_dim=len(feat_cols),
        d_model=64,
        hidden_dim=64,
        num_layers=1,
        dropout=0.20,
        max_seq_len=50,
        bottleneck_dim=24,
        num_trees=4,
        tree_depth=3,
        use_tree_head=True,
        tree_residual_weight=0.5,
    )
    opt_easp, p_va_easp, res_easp = run_torch_training_experiment(
        exp_id="FINAL_OptEASPNetV2_Full",
        phase="phase4_full_train",
        model_family="opt_easp_net_v2",
        feature_set="F3_expanded_nonredundant",
        model=opt_easp,
        tr_tensors=tr_full,
        va_tensors=va_full,
        lr=lr,
        weight_decay=wd,
        batch_size=bs,
        max_epochs=8,
        patience=3,
        pos_weight=1.0,
        focal_gamma=0.0,
        scheduler_type=sched,
        lambda_entropy=0.005,
        lambda_balance=0.0,
        pass_tau=True,
    )
    torch.save({"state_dict": opt_easp.state_dict(), "best_tau": res_easp["best_tau"], "feat_cols": feat_cols}, OPT_CKPT_DIR / "opt_easp_net_v2.pt")

    # B. Full OptGRU
    opt_gru = OptGRU(vocab_sizes=vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64, dropout=0.20)
    opt_gru, p_va_gru, res_gru = run_torch_training_experiment(
        exp_id="FINAL_OptGRU_Full",
        phase="phase4_full_train",
        model_family="opt_gru",
        feature_set="F3_expanded_nonredundant",
        model=opt_gru,
        tr_tensors=tr_full,
        va_tensors=va_full,
        lr=lr,
        weight_decay=wd,
        batch_size=bs,
        max_epochs=8,
        patience=3,
        pos_weight=1.0,
        focal_gamma=0.0,
        scheduler_type=sched,
        lambda_entropy=0.0,
        lambda_balance=0.0,
        pass_tau=False,
    )
    torch.save({"state_dict": opt_gru.state_dict(), "feat_cols": feat_cols}, OPT_CKPT_DIR / "opt_gru.pt")

    # Free heavy train tensors before loading tabular GBDT matrices (8 GB RAM protection!)
    del tr_full

    # C. Load tabular train & val unscaled matrices for GBDTs & SeqDT v2
    tr_df = pd.read_parquet(OPT_FEAT_DIR / "train_features_v2.parquet", columns=["target", *feat_cols])
    va_df = pd.read_parquet(OPT_FEAT_DIR / "val_features_v2.parquet", columns=["target", "completion_ratio", *feat_cols])
    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=int)
    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=int)
    del tr_df

    # Load Phase 4 OptLightGBM_v2
    opt_lgb = joblib.load(OPT_CKPT_DIR / "opt_lightgbm_v2.joblib")
    p_va_lgb = opt_lgb.predict_proba(X_va)[:, 1]

    # D. Calibrated OptXGBoost_v2 on full 480k
    t_xgb = time.perf_counter()
    opt_xgb = xgb.XGBClassifier(
        n_estimators=700,
        max_depth=6,
        learning_rate=0.035,
        min_child_weight=100,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=1.0,
        eval_metric="aucpr",
        early_stopping_rounds=45,
        tree_method="hist",
        n_jobs=6,
        random_state=42,
    )
    opt_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    fit_xgb = round(time.perf_counter() - t_xgb, 2)
    p_va_xgb = opt_xgb.predict_proba(X_va)[:, 1]
    m_xgb_va = evaluate_val_comprehensive(y_va, p_va_xgb)
    joblib.dump(opt_xgb, OPT_CKPT_DIR / "opt_xgboost_v2.joblib")
    append_experiment_registry({
        "experiment_id": "FINAL_OptXGBoost_v2_Full",
        "phase": "phase4_full_train",
        "model_family": "opt_xgboost_v2",
        "feature_set": "F3_expanded_nonredundant",
        "n_features": len(feat_cols),
        "loss_config": "calibrated_logloss_spw1.0",
        "hyperparams": f"depth=6,lr=0.035,best_iter={opt_xgb.best_iteration}",
        "fit_seconds": fit_xgb,
        "best_epoch": int(opt_xgb.best_iteration),
        **m_xgb_va,
    })
    print(f"  [FINAL_OptXGBoost_v2_Full     ] it={opt_xgb.best_iteration:3d} ({fit_xgb:5.1f}s) | PR={m_xgb_va['val_pr_auc']:.5f} | BestAcc={m_xgb_va['val_acc_opt']*100:.3f}%", flush=True)

    # E. Calibrated OptSeqDT_v2 (interpretable single tree on F3)
    t_sdt = time.perf_counter()
    best_sdt, best_sdt_pr, best_sdt_cfg = None, -1.0, {}
    for md in (8, 10):
        for msl in (150, 300):
            for alpha in (0.0, 0.00003):
                sdt = DecisionTreeClassifier(max_depth=md, min_samples_leaf=msl, ccp_alpha=alpha, random_state=42)
                sdt.fit(X_tr, y_tr)
                p_s = sdt.predict_proba(X_va)[:, 1]
                pr_s = float(average_precision_score(y_va, p_s))
                if pr_s > best_sdt_pr:
                    best_sdt_pr = pr_s
                    best_sdt = sdt
                    best_sdt_cfg = {"max_depth": md, "min_samples_leaf": msl, "ccp_alpha": alpha}
    fit_sdt = round(time.perf_counter() - t_sdt, 2)
    assert best_sdt is not None
    p_va_sdt = best_sdt.predict_proba(X_va)[:, 1]
    m_sdt_va = evaluate_val_comprehensive(y_va, p_va_sdt)
    joblib.dump({"model": best_sdt, "cfg": best_sdt_cfg, "feat_cols": feat_cols}, OPT_CKPT_DIR / "opt_seqdt_v2.joblib")
    append_experiment_registry({
        "experiment_id": "FINAL_OptSeqDT_v2_Full",
        "phase": "phase4_full_train",
        "model_family": "opt_seqdt_v2",
        "feature_set": "F3_expanded_nonredundant",
        "n_features": len(feat_cols),
        "loss_config": "calibrated_gini_unweighted",
        "hyperparams": str(best_sdt_cfg),
        "fit_seconds": fit_sdt,
        "best_epoch": best_sdt_cfg["max_depth"],
        **m_sdt_va,
    })
    print(f"  [FINAL_OptSeqDT_v2_Full       ] d={best_sdt_cfg['max_depth']:2d} ({fit_sdt:5.1f}s) | PR={m_sdt_va['val_pr_auc']:.5f} | BestAcc={m_sdt_va['val_acc_opt']*100:.3f}%", flush=True)

    # F. Hybrid Neural-GBDT Fusion (EASPNetV2 + OptLightGBM_v2) with single blending scalar tuned strictly on VAL
    best_w, best_blend_pr = 0.5, -1.0
    l_easp_va = logit(np.clip(p_va_easp, 1e-6, 1.0 - 1e-6))
    l_lgb_va = logit(np.clip(p_va_lgb, 1e-6, 1.0 - 1e-6))
    for w in (0.15, 0.25, 0.35, 0.45, 0.55):
        pb = expit(w * l_easp_va + (1.0 - w) * l_lgb_va)
        pr_b = float(average_precision_score(y_va, pb))
        if pr_b > best_blend_pr:
            best_blend_pr = pr_b
            best_w = w
    p_va_blend = expit(best_w * l_easp_va + (1.0 - best_w) * l_lgb_va)
    m_blend_va = evaluate_val_comprehensive(y_va, p_va_blend)
    append_experiment_registry({
        "experiment_id": "FINAL_Hybrid_EASP_LGBM_Blend",
        "phase": "phase4_full_train",
        "model_family": "hybrid_easp_lgbm",
        "feature_set": "F3_expanded_nonredundant",
        "n_features": len(feat_cols),
        "loss_config": "logit_fusion_calibrated",
        "hyperparams": f"w_easp={best_w}",
        "fit_seconds": 0.1,
        "best_epoch": 1,
        **m_blend_va,
    })
    del X_tr, y_tr

    # =========================================================================
    # PHASE 5: THRESHOLD OPTIMIZATION STRICTLY ON VALIDATION (160,000 rows)
    # =========================================================================
    print("\n=== PHASE 5: VALIDATION THRESHOLD SELECTION (STRICTLY VAL) ===", flush=True)
    val_preds = {
        "opt_easp_net_v2": p_va_easp,
        "opt_gru": p_va_gru,
        "opt_lightgbm_v2": p_va_lgb,
        "opt_xgboost_v2": p_va_xgb,
        "opt_seqdt_v2": p_va_sdt,
        "hybrid_easp_lgbm": p_va_blend,
    }

    selected_thresholds: dict[str, dict[str, float]] = {}
    th_lines = [
        "# Phase 5: Validation Threshold Selection & Precision-Recall Trade-off Report",
        "",
        f"**Validation Split:** `160,000` rows | **Positive Rate:** `9.285%` | **Majority-Class Accuracy Baseline:** `90.715%`",
        "**Constraint Verification:** Every threshold (`th=0.50`, `th_acc_val`, `th_f1_val`) was determined exclusively on `val` without accessing `test_clean` or `test_outage`.",
        "",
        "| Model | PR-AUC | ROC-AUC | ECE | Brier | `th=0.50` Acc | `th_acc_val` | Acc@`th_acc` (Δ vs Maj) | Prec / Rec @`th_acc` | `th_f1_val` | F1@`th_f1` (Acc) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    sweeps: dict[str, Any] = {}
    for mname, pv in val_preds.items():
        comp = evaluate_val_comprehensive(y_va, pv)
        selected_thresholds[mname] = {
            "th_default_05": 0.50,
            "th_acc_val": float(comp["val_acc_opt_th"]),
            "th_f1_val": float(comp["val_f1_opt_th"]),
        }
        sweeps[mname] = {"summary": comp, "sweep": _threshold_sweep_table(y_va, pv)}
        th_lines.append(
            f"| `{mname}` | {comp['val_pr_auc']:.5f} | {comp['val_roc_auc']:.5f} | {comp['val_ece']:.4f} | {comp['val_brier']:.4f} | "
            f"{comp['val_acc_th05']*100:.3f}% | {comp['val_acc_opt_th']:.4f} | {comp['val_acc_opt']*100:.3f}% ({comp['val_acc_gain_vs_maj']*100:+.3f}%) | "
            f"{comp['val_acc_opt_prec']*100:.1f}% / {comp['val_acc_opt_rec']*100:.2f}% | {comp['val_f1_opt_th']:.4f} | "
            f"{comp['val_f1_opt']:.4f} ({comp['val_f1_opt_acc']*100:.2f}%) |"
        )
        print(
            f"  {mname:18s} | th_acc={comp['val_acc_opt_th']:.4f} -> ValAcc={comp['val_acc_opt']*100:.3f}% "
            f"(Δ={comp['val_acc_gain_vs_maj']*100:+.3f}%, P={comp['val_acc_opt_prec']*100:.1f}%, R={comp['val_acc_opt_rec']*100:.2f}%) | "
            f"th_f1={comp['val_f1_opt_th']:.4f} -> F1={comp['val_f1_opt']:.4f}",
            flush=True,
        )

    th_lines += [
        "",
        "## Threshold Sweep Detail (`hybrid_easp_lgbm` & `opt_easp_net_v2` on `val`)",
        "",
        "### `opt_easp_net_v2`",
        "| Threshold | Accuracy | Precision | Recall | FPR | F1 | TP | FP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sweeps["opt_easp_net_v2"]["sweep"]:
        th_lines.append(f"| {r['threshold']:.2f} | {r['accuracy']*100:.3f}% | {r['precision']*100:.2f}% | {r['recall']*100:.2f}% | {r['fpr']*100:.2f}% | {r['f1']:.4f} | {r['tp']} | {r['fp']} |")
    th_lines += [
        "",
        "### `hybrid_easp_lgbm`",
        "| Threshold | Accuracy | Precision | Recall | FPR | F1 | TP | FP |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sweeps["hybrid_easp_lgbm"]["sweep"]:
        th_lines.append(f"| {r['threshold']:.2f} | {r['accuracy']*100:.3f}% | {r['precision']*100:.2f}% | {r['recall']*100:.2f}% | {r['fpr']*100:.2f}% | {r['f1']:.4f} | {r['tp']} | {r['fp']} |")

    (OPT_RESULTS_DIR / "threshold_analysis.md").write_text("\n".join(th_lines) + "\n", encoding="utf-8")
    del va_full, X_va

    # =========================================================================
    # PHASES 6 & 7: FROZEN FINAL EVALUATION ON UNTOUCHED TEST SET
    # =========================================================================
    print("\n=== PHASES 6 & 7: FROZEN EVALUATION ON UNTOUCHED test_clean (320k) & test_outage (80k) ===", flush=True)
    _ensure_frozen_test_v2_features(all_v2_cols)

    final_results: dict[str, Any] = {
        "blend_weight_easp": best_w,
        "selected_thresholds_val": selected_thresholds,
        "val_sweeps": sweeps,
        "test_clean": {},
        "test_outage": {},
    }

    for split_name in ("test_clean", "test_outage"):
        te_tensors, te_meta = load_v2_sequence_tensors(split_name, feat_cols, max_seq_len=50, subsample_n=None, seed=42)
        te_unscaled_df = pd.read_parquet(OPT_FEAT_DIR / f"{split_name}_features_v2.parquet", columns=["target", "completion_ratio", *feat_cols])
        X_te = te_unscaled_df[feat_cols].to_numpy(dtype=np.float32)
        y_te = te_unscaled_df["target"].to_numpy(dtype=int)
        ratios_te = te_unscaled_df["completion_ratio"].to_numpy(dtype=float)

        split_preds: dict[str, tuple[np.ndarray, float]] = {}

        t0 = time.perf_counter()
        p_easp_te = predict_model_probs(opt_easp, te_tensors, batch_size=4096, tau=res_easp["best_tau"], pass_tau=True)
        split_preds["opt_easp_net_v2"] = (p_easp_te, round(((time.perf_counter() - t0) * 1000.0) / (len(y_te) / 1000.0), 3))

        t0 = time.perf_counter()
        p_gru_te = predict_model_probs(opt_gru, te_tensors, batch_size=4096, pass_tau=False)
        split_preds["opt_gru"] = (p_gru_te, round(((time.perf_counter() - t0) * 1000.0) / (len(y_te) / 1000.0), 3))

        t0 = time.perf_counter()
        p_lgb_te = opt_lgb.predict_proba(X_te)[:, 1]
        split_preds["opt_lightgbm_v2"] = (p_lgb_te, round(((time.perf_counter() - t0) * 1000.0) / (len(y_te) / 1000.0), 3))

        t0 = time.perf_counter()
        p_xgb_te = opt_xgb.predict_proba(X_te)[:, 1]
        split_preds["opt_xgboost_v2"] = (p_xgb_te, round(((time.perf_counter() - t0) * 1000.0) / (len(y_te) / 1000.0), 3))

        t0 = time.perf_counter()
        p_sdt_te = best_sdt.predict_proba(X_te)[:, 1]
        split_preds["opt_seqdt_v2"] = (p_sdt_te, round(((time.perf_counter() - t0) * 1000.0) / (len(y_te) / 1000.0), 3))

        t0 = time.perf_counter()
        p_blend_te = expit(
            best_w * logit(np.clip(p_easp_te, 1e-6, 1.0 - 1e-6))
            + (1.0 - best_w) * logit(np.clip(p_lgb_te, 1e-6, 1.0 - 1e-6))
        )
        split_preds["hybrid_easp_lgbm"] = (
            p_blend_te,
            round(split_preds["opt_easp_net_v2"][1] + split_preds["opt_lightgbm_v2"][1], 3),
        )

        split_res: dict[str, Any] = {}
        maj_acc = float(max(y_te.mean(), 1.0 - y_te.mean()))
        for mname, (pte, inf_ms) in split_preds.items():
            ths = selected_thresholds[mname]
            split_res[mname] = {
                "inference_ms_per_1k": inf_ms,
                "majority_baseline_acc": round(maj_acc, 6),
                "op_th_05": _full_eval_metrics(y_te, pte, ths["th_default_05"]),
                "op_th_acc_val": _full_eval_metrics(y_te, pte, ths["th_acc_val"]),
                "op_th_f1_val": _full_eval_metrics(y_te, pte, ths["th_f1_val"]),
                "prefix_stages_th_acc": _prefix_breakdown(y_te, pte, ratios_te, ths["th_acc_val"]),
                "prefix_stages_th_f1": _prefix_breakdown(y_te, pte, ratios_te, ths["th_f1_val"]),
            }
            if split_name == "test_clean":
                oa = split_res[mname]["op_th_acc_val"]
                o5 = split_res[mname]["op_th_05"]
                of = split_res[mname]["op_th_f1_val"]
                print(
                    f"  [test_clean | {mname:18s}] PR={oa['pr_auc']:.5f} | ROC={oa['roc_auc']:.5f} | "
                    f"Acc@0.5={o5['accuracy']*100:.3f}% | Acc@th_acc={oa['accuracy']*100:.3f}% (Δ={oa['accuracy']*100 - maj_acc*100:+.3f}%, "
                    f"P={oa['precision']*100:.1f}%, R={oa['recall']*100:.2f}%, FPR={oa['fpr']*100:.2f}%) | "
                    f"F1@th_f1={of['f1']:.4f} (P={of['precision']*100:.1f}%, R={of['recall']*100:.1f}%)",
                    flush=True,
                )

        final_results[split_name] = split_res
        del te_tensors, te_unscaled_df, X_te

    (OPT_RESULTS_DIR / "final_optimization_results.json").write_text(json.dumps(final_results, indent=2), encoding="utf-8")

    # =========================================================================
    # PHASE 8: COMPREHENSIVE FINAL OPTIMIZATION REPORT
    # =========================================================================
    base_cmp = json.loads((PROJECT_ROOT / "results" / "final_model_comparison.json").read_text(encoding="utf-8"))["models"]
    tc = final_results["test_clean"]
    maj = 0.894925

    rep = [
        "# Phase 6–8: Final Optimization Report on Untouched `test_clean` & `test_outage`",
        "",
        f"**Test Set (`test_clean`):** `320,000` prefixes (`33,624` positive = `10.5075%`, **Majority-Class Accuracy Baseline = `89.4925%`**)",
        f"**Outage Stress Set (`test_outage`):** `80,000` prefixes (`1,256` positive = `1.57%`)",
        f"**Hybrid Blend Weight (Selected on `val`):** `w_easp = {best_w}`, `w_lgbm = {1.0 - best_w:.2f}`",
        "",
        "## 1. Accuracy & High-Precision Operating Point (`test_clean`, `th` Selected Strictly on `val`)",
        "",
        "| Model | Val-Selected Th | Accuracy | Δ vs Majority (89.49%) | Precision | Purchase Recall | FPR | PR-AUC | ROC-AUC | Confusion (`TN / FP / FN / TP`) | Inf (ms/1k) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        f"| *Majority-Class Baseline* | — | **89.4925%** | +0.000% | 0.0% | 0.00% | 0.00% | — | 0.5000 | `286376 / 0 / 33624 / 0` | 0.000 |",
    ]
    for mname in ("opt_easp_net_v2", "opt_gru", "opt_lightgbm_v2", "opt_xgboost_v2", "opt_seqdt_v2", "hybrid_easp_lgbm"):
        d = tc[mname]["op_th_acc_val"]
        d05 = tc[mname]["op_th_05"]
        cm = f"`{d['tn']} / {d['fp']} / {d['fn']} / {d['tp']}`"
        rep.append(
            f"| **`{mname}` (`th_acc_val`)** | {d['threshold']:.4f} | **{d['accuracy']*100:.3f}%** | {d['accuracy']*100 - maj*100:+.3f}% | "
            f"{d['precision']*100:.1f}% | {d['recall']*100:.2f}% | {d['fpr']*100:.2f}% | {d['pr_auc']:.4f} | {d['roc_auc']:.4f} | {cm} | {tc[mname]['inference_ms_per_1k']:.2f} |"
        )
        rep.append(
            f"| `{mname}` (`th=0.50`) | 0.5000 | {d05['accuracy']*100:.3f}% | {d05['accuracy']*100 - maj*100:+.3f}% | "
            f"{d05['precision']*100:.1f}% | {d05['recall']*100:.2f}% | {d05['fpr']*100:.2f}% | {d05['pr_auc']:.4f} | {d05['roc_auc']:.4f} | `{d05['tn']} / {d05['fp']} / {d05['fn']} / {d05['tp']}` | {tc[mname]['inference_ms_per_1k']:.2f} |"
        )

    rep += [
        "",
        "## 2. F1-Optimized Operating Point Comparison vs Original Benchmarks (`test_clean`)",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for orig_k, orig_lbl in [
        ("logistic_regression", "*Orig Logistic Regression*"),
        ("lightgbm", "*Orig LightGBM*"),
        ("seqdt", "*Orig SeqDT*"),
        ("easp_net", "*Orig EASP-Net v1*"),
    ]:
        om = base_cmp[orig_k]["test_clean_metrics"]
        rep.append(
            f"| {orig_lbl} | {om['pr_auc']:.4f} | {om['roc_auc']:.4f} | {om['f1']:.4f} | {om['precision']*100:.2f}% | {om['recall']*100:.2f}% | {om['accuracy']*100:.2f}% | {om['brier_score']:.4f} | — |"
        )
    for mname in ("opt_seqdt_v2", "opt_gru", "opt_easp_net_v2", "opt_xgboost_v2", "opt_lightgbm_v2", "hybrid_easp_lgbm"):
        d = tc[mname]["op_th_f1_val"]
        rep.append(
            f"| **`{mname}`** | **{d['pr_auc']:.4f}** | **{d['roc_auc']:.4f}** | **{d['f1']:.4f}** | {d['precision']*100:.2f}% | {d['recall']*100:.2f}% | {d['accuracy']*100:.2f}% | {d['brier']:.4f} | {d['ece']:.4f} |"
        )

    rep += [
        "",
        "## 3. Prefix-Level Breakdown (`test_clean` at `20% / 40% / 60% / 80%` Completion)",
        "",
        "| Model | Stage | PR-AUC | ROC-AUC | Acc (`th_acc`) | Prec / Rec (`th_acc`) | F1 (`th_f1`) | Acc (`th_f1`) |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for mname in ("opt_easp_net_v2", "opt_lightgbm_v2", "hybrid_easp_lgbm"):
        for st in ("20%", "40%", "60%", "80%"):
            sa = tc[mname]["prefix_stages_th_acc"][st]
            sf = tc[mname]["prefix_stages_th_f1"][st]
            rep.append(
                f"| `{mname}` | {st} | {sa['pr_auc']:.4f} | {sa['roc_auc']:.4f} | {sa['accuracy']*100:.3f}% | "
                f"{sa['precision']*100:.1f}% / {sa['recall']*100:.2f}% | {sf['f1']:.4f} | {sf['accuracy']*100:.2f}% |"
            )

    (OPT_RESULTS_DIR / "final_optimization_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    return final_results


if __name__ == "__main__":
    run_phases_5_to_8()
