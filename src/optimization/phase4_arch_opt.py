"""Phase 4: Architecture Optimization (OptGRU, OptLSTM, LightTransformer, EASPNetV2, OptLightGBM)."""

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
from sklearn.metrics import average_precision_score

from src.optimization.common import (
    OPT_CKPT_DIR,
    OPT_FEAT_DIR,
    OPT_RESULTS_DIR,
    append_experiment_registry,
    evaluate_val_comprehensive,
    load_v2_sequence_tensors,
    run_torch_training_experiment,
)
from src.optimization.optimized_models import (
    EASPNetV2,
    LightTransformerFusion,
    OptGRU,
    OptLSTM,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_phase4_architecture_optimization() -> dict[str, Any]:
    torch.set_num_threads(6)
    schema = json.loads((OPT_CKPT_DIR / "feature_schema_v2.json").read_text(encoding="utf-8"))
    feat_cols = schema["selected_feature_cols"]  # F3_expanded_nonredundant (89 features)
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    # Pick winning training hyperparameters from Phase 3 automatically (preferring high PR-AUC + calibrated Brier)
    p3 = json.loads((OPT_RESULTS_DIR / "phase3_results.json").read_text(encoding="utf-8"))["v2_results"]
    # Select best calibrated BCE candidate (pos_weight=1.0, focal_gamma=0.0 -> ECE <= 0.005)
    cal_candidates = [r for r in p3 if "posw=1.0,focal_g=0.0" in r["loss_config"]]
    best_cfg = max(cal_candidates, key=lambda r: r["val_pr_auc"]) if cal_candidates else max(p3, key=lambda r: r["val_pr_auc"])

    # Parse hyperparameters from winning Phase 3 entry
    hp_dict = dict(item.split("=") for item in best_cfg["hyperparams"].split(","))
    loss_dict = dict(item.split("=") for item in best_cfg["loss_config"].split(","))
    lr = float(hp_dict.get("lr", 2e-3))
    bs = int(hp_dict.get("bs", 2048))
    wd = float(hp_dict.get("wd", 1e-4))
    sched = str(hp_dict.get("sched", "cosine"))
    pos_weight = float(loss_dict.get("posw", 1.0))
    focal_gamma = float(loss_dict.get("focal_g", 0.0))

    print(f"=== PHASE 4: ARCHITECTURE COMPARISON (using Phase 3 config: {best_cfg['experiment_id']}) ===", flush=True)
    tr_sub, _ = load_v2_sequence_tensors("train", feat_cols, max_seq_len=50, subsample_n=200000, seed=42)
    va_full, _ = load_v2_sequence_tensors("val", feat_cols, max_seq_len=50, subsample_n=None, seed=42)

    arch_specs: list[tuple[str, str, torch.nn.Module, bool]] = [
        (
            "P4_A1_OptGRU",
            "opt_gru",
            OptGRU(vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64, dropout=0.20),
            False,
        ),
        (
            "P4_A2_OptLSTM",
            "opt_lstm",
            OptLSTM(vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64, dropout=0.20),
            False,
        ),
        (
            "P4_A3_LightTransformer",
            "light_transformer",
            LightTransformerFusion(vocab_sizes, tabular_dim=len(feat_cols), d_model=64, nhead=4, num_layers=2, dropout=0.20),
            False,
        ),
        (
            "P4_A4_EASPNetV2_TreeSkip",
            "easp_net_v2",
            EASPNetV2(
                vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
                dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3,
                use_tree_head=True, tree_residual_weight=0.5,
            ),
            True,
        ),
        (
            "P4_A5_EASPNetV2_LinearGate",
            "easp_net_v2_linear",
            EASPNetV2(
                vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
                dropout=0.20, bottleneck_dim=24, num_trees=4, tree_depth=3,
                use_tree_head=False,
            ),
            True,
        ),
    ]

    results = []
    for exp_id, family, mod, pass_tau in arch_specs:
        _, _, res = run_torch_training_experiment(
            exp_id=exp_id,
            phase="phase4_architecture",
            model_family=family,
            feature_set="F3_expanded_nonredundant",
            model=mod,
            tr_tensors=tr_sub,
            va_tensors=va_full,
            lr=lr,
            weight_decay=wd,
            batch_size=bs,
            max_epochs=6,
            patience=2,
            pos_weight=pos_weight,
            focal_gamma=focal_gamma,
            scheduler_type=sched,
            lambda_entropy=0.005,
            lambda_balance=0.0,
            pass_tau=pass_tau,
        )
        results.append(res["row"])

    # Also compare Tuned Calibrated LightGBM on the exact same F3_expanded_nonredundant (full 480k vs 200k)
    tr_df = pd.read_parquet(OPT_FEAT_DIR / "train_features_v2.parquet", columns=["target", *feat_cols])
    va_df = pd.read_parquet(OPT_FEAT_DIR / "val_features_v2.parquet", columns=["target", *feat_cols])
    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=int)
    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=int)

    def _lgb_pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    t0 = time.perf_counter()
    lgb_opt = lgb.LGBMClassifier(
        n_estimators=700,
        num_leaves=63,
        learning_rate=0.035,
        min_child_samples=150,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=1.0,
        metric="None",
        n_jobs=6,
        random_state=42,
        verbose=-1,
    )
    lgb_opt.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric=_lgb_pr,
        callbacks=[lgb.early_stopping(45, first_metric_only=True, verbose=False)],
    )
    fit_s = round(time.perf_counter() - t0, 2)
    p_va_lgb = lgb_opt.predict_proba(X_va)[:, 1]
    m_lgb = evaluate_val_comprehensive(y_va, p_va_lgb)
    lgb_row = {
        "experiment_id": "P4_A6_OptLightGBM_Calibrated",
        "phase": "phase4_architecture",
        "model_family": "lightgbm_v2",
        "feature_set": "F3_expanded_nonredundant",
        "n_features": len(feat_cols),
        "loss_config": "calibrated_logloss_spw1.0",
        "hyperparams": f"leaves=63,lr=0.035,best_iter={lgb_opt.best_iteration_}",
        "fit_seconds": fit_s,
        "best_epoch": int(lgb_opt.best_iteration_ or 0),
        **m_lgb,
    }
    append_experiment_registry(lgb_row)
    joblib.dump(lgb_opt, OPT_CKPT_DIR / "opt_lightgbm_v2.joblib")
    results.append(lgb_row)
    print(
        f"  [P4_A6_OptLightGBM_Calibrated ] iter={lgb_row['best_epoch']:3d} ({fit_s:5.1f}s) | "
        f"PR={m_lgb['val_pr_auc']:.5f} | ROC={m_lgb['val_roc_auc']:.5f} | ECE={m_lgb['val_ece']:.4f} | "
        f"Acc@0.5={m_lgb['val_acc_th05']*100:.3f}% | BestAcc={m_lgb['val_acc_opt']*100:.3f}% (Δ={m_lgb['val_acc_gain_vs_maj']*100:+.3f}%)",
        flush=True,
    )

    lines = [
        "# Phase 4: Architecture Optimization & Comparison Report",
        "",
        f"**Selected Phase 3 Training Config:** `{best_cfg['experiment_id']}` (`{best_cfg['loss_config']}`, `{best_cfg['hyperparams']}`)",
        "",
        "| Architecture | Family | Fit (s) | PR-AUC | ROC-AUC | Brier | ECE | Acc@0.5 | Best Val Acc (Gain) | F1 (opt) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['experiment_id']}` | `{r['model_family']}` | {r['fit_seconds']:.1f} | "
            f"{r['val_pr_auc']:.5f} | {r['val_roc_auc']:.5f} | {r['val_brier']:.4f} | {r['val_ece']:.4f} | "
            f"{r['val_acc_th05']*100:.3f}% | {r['val_acc_opt']*100:.3f}% ({r['val_acc_gain_vs_maj']*100:+.3f}%) | {r['val_f1_opt']:.4f} |"
        )
    (OPT_RESULTS_DIR / "architecture_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OPT_RESULTS_DIR / "phase4_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"results": results, "phase3_config": best_cfg}


if __name__ == "__main__":
    run_phase4_architecture_optimization()
