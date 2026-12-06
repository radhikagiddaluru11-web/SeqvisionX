"""Phase 10.3: Prefix-Specific Learning (20%, 40%, 60%, 80%) vs Shared Model (Train + Val ONLY)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.optimization.common import evaluate_val_comprehensive


PROJECT_ROOT = Path(__file__).resolve().parents[2]
V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
P10_REG = P10_DIR / "phase10_experiment_registry.csv"


P10_REG_FIELDS = [
    "experiment_id",
    "phase",
    "model_family",
    "scope",
    "n_features",
    "fit_seconds",
    "val_pr_auc",
    "val_roc_auc",
    "val_brier",
    "val_ece",
    "val_acc_th05",
    "val_acc_opt",
    "val_acc_opt_prec",
    "val_acc_opt_rec",
    "val_f1_opt",
    "val_maj_acc",
]


def log_p10_experiment(row: dict[str, Any]) -> None:
    P10_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if P10_REG.exists():
        with P10_REG.open("r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))
    existing = [r for r in existing if r.get("experiment_id") != row.get("experiment_id")]
    existing.append({k: row.get(k, "") for k in P10_REG_FIELDS})
    with P10_REG.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=P10_REG_FIELDS)
        w.writeheader()
        w.writerows(existing)


def run_phase10_3_prefix_models() -> dict[str, Any]:
    P10_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    P10_DIR.mkdir(parents=True, exist_ok=True)
    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = schema["v3_pruned_cols"]

    tr_df = pd.read_parquet(V3_DIR / "train_features_v3.parquet", columns=["target", "completion_ratio", *feat_cols])
    va_df = pd.read_parquet(V3_DIR / "val_features_v3.parquet", columns=["target", "completion_ratio", *feat_cols])

    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=int)
    r_tr = tr_df["completion_ratio"].to_numpy(dtype=float)

    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=int)
    r_va = va_df["completion_ratio"].to_numpy(dtype=float)

    def _lgb_pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    def _fit_lgb(Xt: np.ndarray, yt: np.ndarray, Xv: np.ndarray, yv: np.ndarray) -> tuple[lgb.LGBMClassifier, float]:
        t0 = time.perf_counter()
        clf = lgb.LGBMClassifier(
            n_estimators=700,
            num_leaves=63,
            learning_rate=0.035,
            min_child_samples=120,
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
        clf.fit(
            Xt, yt,
            eval_set=[(Xv, yv)],
            eval_metric=_lgb_pr,
            callbacks=[lgb.early_stopping(45, first_metric_only=True, verbose=False)],
        )
        return clf, round(time.perf_counter() - t0, 2)

    print("=== PHASE 10.3: PREFIX-SPECIFIC vs SHARED MODEL COMPARISON (V3 125 FEATS, TRAIN -> VAL) ===", flush=True)
    # 1. Shared model trained on all 480k
    shared_clf, shared_sec = _fit_lgb(X_tr, y_tr, X_va, y_va)
    joblib.dump(shared_clf, P10_CKPT_DIR / "p10_lgb_shared_v3.joblib")
    p_va_shared = shared_clf.predict_proba(X_va)[:, 1]
    shared_all_m = evaluate_val_comprehensive(y_va, p_va_shared)
    log_p10_experiment({
        "experiment_id": "P10_3_Shared_LGBM_V3",
        "phase": "phase10_3_prefix",
        "model_family": "lightgbm_v3",
        "scope": "shared_all",
        "n_features": len(feat_cols),
        "fit_seconds": shared_sec,
        **{k: shared_all_m[k] for k in ["val_pr_auc", "val_roc_auc", "val_brier", "val_ece", "val_acc_th05", "val_acc_opt", "val_acc_opt_prec", "val_acc_opt_rec", "val_f1_opt", "val_maj_acc"]},
    })

    # 2. Separate prefix-specific models for 20%, 40%, 60%, 80%
    p_va_prefix_combined = np.zeros_like(p_va_shared)
    prefix_models: dict[str, lgb.LGBMClassifier] = {}
    stage_comparisons = []

    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r * 100))}%"
        m_tr = r_tr == r
        m_va = r_va == r

        clf_r, sec_r = _fit_lgb(X_tr[m_tr], y_tr[m_tr], X_va[m_va], y_va[m_va])
        prefix_models[lbl] = clf_r
        p_spec = clf_r.predict_proba(X_va[m_va])[:, 1]
        p_va_prefix_combined[m_va] = p_spec

        m_spec = evaluate_val_comprehensive(y_va[m_va], p_spec)
        m_shar = evaluate_val_comprehensive(y_va[m_va], p_va_shared[m_va])
        m_avg = evaluate_val_comprehensive(y_va[m_va], 0.5 * p_spec + 0.5 * p_va_shared[m_va])

        stage_comparisons.append({
            "stage": lbl,
            "shared_pr": m_shar["val_pr_auc"],
            "spec_pr": m_spec["val_pr_auc"],
            "blend_pr": m_avg["val_pr_auc"],
            "shared_roc": m_shar["val_roc_auc"],
            "spec_roc": m_spec["val_roc_auc"],
            "blend_roc": m_avg["val_roc_auc"],
            "shared_acc_opt": m_shar["val_acc_opt"],
            "spec_acc_opt": m_spec["val_acc_opt"],
            "shared_f1": m_shar["val_f1_opt"],
            "spec_f1": m_spec["val_f1_opt"],
            "fit_sec": sec_r,
        })
        print(
            f"  Stage {lbl} | Shared PR={m_shar['val_pr_auc']:.5f} vs Spec PR={m_spec['val_pr_auc']:.5f} vs 50/50={m_avg['val_pr_auc']:.5f} | "
            f"AccOpt: {m_shar['val_acc_opt']*100:.3f}% vs {m_spec['val_acc_opt']*100:.3f}%",
            flush=True,
        )

    joblib.dump(prefix_models, P10_CKPT_DIR / "p10_lgb_prefix_specific_v3.joblib")

    spec_all_m = evaluate_val_comprehensive(y_va, p_va_prefix_combined)
    blend_all_m = evaluate_val_comprehensive(y_va, 0.5 * p_va_prefix_combined + 0.5 * p_va_shared)
    for eid, scope, mm in [
        ("P10_3_PrefixSpecific_LGBM_V3", "prefix_specific_all", spec_all_m),
        ("P10_3_SharedPlusPrefix_50_50", "shared_plus_prefix", blend_all_m),
    ]:
        log_p10_experiment({
            "experiment_id": eid,
            "phase": "phase10_3_prefix",
            "model_family": "lightgbm_v3",
            "scope": scope,
            "n_features": len(feat_cols),
            "fit_seconds": sum(s["fit_sec"] for s in stage_comparisons),
            **{k: mm[k] for k in ["val_pr_auc", "val_roc_auc", "val_brier", "val_ece", "val_acc_th05", "val_acc_opt", "val_acc_opt_prec", "val_acc_opt_rec", "val_f1_opt", "val_maj_acc"]},
        })

    print(
        f"  Overall Val | Shared PR={shared_all_m['val_pr_auc']:.5f} | Prefix-Specific PR={spec_all_m['val_pr_auc']:.5f} | "
        f"50/50 PR={blend_all_m['val_pr_auc']:.5f} | BestAcc={blend_all_m['val_acc_opt']*100:.3f}%",
        flush=True,
    )

    lines = [
        "# Phase 10.3: Prefix-Specific Models vs Shared Model Comparison (`val`, 160k Prefixes)",
        "",
        f"- **Shared `LightGBM V3` (480k train):** `PR-AUC = {shared_all_m['val_pr_auc']:.5f}`, `ROC-AUC = {shared_all_m['val_roc_auc']:.5f}`, `Acc@th_acc = {shared_all_m['val_acc_opt']*100:.3f}%`",
        f"- **Prefix-Specific `LightGBM V3` (4×120k specialized models):** `PR-AUC = {spec_all_m['val_pr_auc']:.5f}`, `ROC-AUC = {spec_all_m['val_roc_auc']:.5f}`, `Acc@th_acc = {spec_all_m['val_acc_opt']*100:.3f}%`",
        f"- **Shared + Prefix-Specific (50/50 Blend):** `PR-AUC = {blend_all_m['val_pr_auc']:.5f}`, `ROC-AUC = {blend_all_m['val_roc_auc']:.5f}`, `Acc@th_acc = {blend_all_m['val_acc_opt']*100:.3f}%`",
        "",
        "| Stage | Shared PR-AUC | Prefix-Specific PR-AUC | 50/50 PR-AUC | Shared ROC-AUC | Spec ROC-AUC | Shared Acc | Spec Acc | Shared F1 | Spec F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stage_comparisons:
        lines.append(
            f"| {s['stage']} | {s['shared_pr']:.5f} | {s['spec_pr']:.5f} | {s['blend_pr']:.5f} | "
            f"{s['shared_roc']:.5f} | {s['spec_roc']:.5f} | {s['shared_acc_opt']*100:.3f}% | {s['spec_acc_opt']*100:.3f}% | "
            f"{s['shared_f1']:.4f} | {s['spec_f1']:.4f} |"
        )
    (P10_DIR / "prefix_model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (P10_DIR / "phase10_3_results.json").write_text(json.dumps({"stages": stage_comparisons, "shared": shared_all_m, "prefix_specific": spec_all_m, "blend": blend_all_m}, indent=2), encoding="utf-8")
    return {"stages": stage_comparisons, "shared": shared_all_m, "prefix_specific": spec_all_m, "blend": blend_all_m}


if __name__ == "__main__":
    run_phase10_3_prefix_models()
