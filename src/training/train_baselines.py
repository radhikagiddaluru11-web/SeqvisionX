"""Phase 6: Train, tune (on val only), checkpoint, and evaluate all 5 baseline models."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml

from src.evaluation.metrics import (
    compute_by_completion_ratio,
    compute_classification_metrics,
    find_optimal_f1_threshold,
)
from src.feature_engineering.feature_validation import ALL_FEATURE_COLS
from src.models.baselines.baseline_wrappers import (
    tune_decision_tree,
    tune_lightgbm,
    tune_logistic_regression,
    tune_random_forest,
    tune_xgboost,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG = PROJECT_ROOT / "configs" / "baseline_models.yaml"


def _load_split_arrays(feat_dir: Path, split: str, scaled: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    suffix = "features_scaled.parquet" if scaled else "features.parquet"
    df = pd.read_parquet(feat_dir / f"{split}_{suffix}")
    X = df[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=int)
    ratios = df["completion_ratio"].to_numpy(dtype=float)
    meta = df[["session_id", "user_id", "target", "completion_ratio", "prefix_len"]].copy()
    return X, y, ratios, meta


def train_and_evaluate_baselines(cfg_path: Path | str = DEFAULT_CFG) -> dict[str, Any]:
    t0_all = time.perf_counter()
    cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
    seed = int(cfg["random_seed"])
    feat_dir = Path(cfg["features_dir"])
    ckpt_dir = Path(cfg["checkpoints_dir"])
    pred_dir = Path(cfg["predictions_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Load unscaled & scaled features
    print("Loading Phase 5 feature matrices...", flush=True)
    X_tr_u, y_tr, _, _ = _load_split_arrays(feat_dir, "train", scaled=False)
    X_va_u, y_va, r_va, m_va = _load_split_arrays(feat_dir, "val", scaled=False)
    X_te_u, y_te, r_te, m_te = _load_split_arrays(feat_dir, "test_clean", scaled=False)
    X_to_u, y_to, r_to, m_to = _load_split_arrays(feat_dir, "test_outage", scaled=False)

    X_tr_s, _, _, _ = _load_split_arrays(feat_dir, "train", scaled=True)
    X_va_s, _, _, _ = _load_split_arrays(feat_dir, "val", scaled=True)
    X_te_s, _, _, _ = _load_split_arrays(feat_dir, "test_clean", scaled=True)
    X_to_s, _, _, _ = _load_split_arrays(feat_dir, "test_outage", scaled=True)

    specs = [
        ("logistic_regression", True, tune_logistic_regression),
        ("decision_tree", False, tune_decision_tree),
        ("random_forest", False, tune_random_forest),
        ("xgboost", False, tune_xgboost),
        ("lightgbm", False, tune_lightgbm),
    ]

    csv_rows: list[dict[str, Any]] = []
    full_results: dict[str, Any] = {}
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    for name, use_scaled, tuner_fn in specs:
        print(f"Tuning & training {name}...", flush=True)
        X_tr = X_tr_s if use_scaled else X_tr_u
        X_va = X_va_s if use_scaled else X_va_u
        X_te = X_te_s if use_scaled else X_te_u
        X_to = X_to_s if use_scaled else X_to_u

        t_hpo = time.perf_counter()
        model, best_params, val_pr = tuner_fn(X_tr, y_tr, X_va, y_va, cfg["models"][name], seed)
        hpo_sec = round(time.perf_counter() - t_hpo, 3)

        # Save checkpoint
        joblib.dump(model, ckpt_dir / f"{name}.joblib")

        # Inference timing on test_clean (320,000 prefixes)
        val_prob = model.predict_proba(X_va)[:, 1]
        opt_thresh = find_optimal_f1_threshold(y_va, val_prob)

        t_inf = time.perf_counter()
        te_prob = model.predict_proba(X_te)[:, 1]
        inf_sec = time.perf_counter() - t_inf
        inf_ms_per_1k = round(1000.0 * inf_sec / (len(X_te) / 1000.0), 4)

        to_prob = model.predict_proba(X_to)[:, 1]

        # Save predictions for Phase 9 significance testing & visualizations
        for sp_name, meta_df, prob_arr in [
            ("val", m_va, val_prob),
            ("test_clean", m_te, te_prob),
            ("test_outage", m_to, to_prob),
        ]:
            out_pred = meta_df.copy()
            out_pred["prob"] = prob_arr.astype(np.float32)
            out_pred["pred"] = (prob_arr >= opt_thresh).astype(int)
            out_pred.to_parquet(pred_dir / f"{name}_{sp_name}.parquet", index=False, compression="zstd")

        val_m = compute_classification_metrics(y_va, val_prob, opt_thresh)
        te_m = compute_classification_metrics(y_te, te_prob, opt_thresh)
        to_m = compute_classification_metrics(y_to, to_prob, opt_thresh)
        te_by_ratio = compute_by_completion_ratio(y_te, te_prob, r_te, opt_thresh)

        peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024**2))

        full_results[name] = {
            "use_scaled_features": use_scaled,
            "best_params": best_params,
            "hpo_total_seconds": hpo_sec,
            "fit_seconds": best_params.get("fit_seconds", hpo_sec),
            "test_clean_inference_seconds": round(inf_sec, 4),
            "inference_ms_per_1k_prefixes": inf_ms_per_1k,
            "val_metrics": val_m,
            "test_clean_metrics": te_m,
            "test_outage_metrics": to_m,
            "test_clean_by_completion": te_by_ratio,
        }

        csv_rows.append({
            "model": name,
            "split": "test_clean",
            "stage": "overall",
            "train_fit_sec": best_params.get("fit_seconds", hpo_sec),
            "inf_ms_per_1k": inf_ms_per_1k,
            **te_m,
        })
        for stg, sm in te_by_ratio.items():
            csv_rows.append({
                "model": name,
                "split": "test_clean",
                "stage": stg,
                "train_fit_sec": best_params.get("fit_seconds", hpo_sec),
                "inf_ms_per_1k": inf_ms_per_1k,
                **sm,
            })
        csv_rows.append({
            "model": name,
            "split": "test_outage",
            "stage": "overall",
            "train_fit_sec": best_params.get("fit_seconds", hpo_sec),
            "inf_ms_per_1k": inf_ms_per_1k,
            **to_m,
        })

        print(
            f"  {name:20s} | val PR-AUC={val_m['pr_auc']:.4f} | "
            f"test_clean PR-AUC={te_m['pr_auc']:.4f}, F1={te_m['f1']:.4f}, ROC-AUC={te_m['roc_auc']:.4f} | "
            f"fit={best_params.get('fit_seconds')}s, inf={inf_ms_per_1k} ms/1k",
            flush=True,
        )

    res_dir = PROJECT_ROOT / "results"
    pd.DataFrame(csv_rows).to_csv(res_dir / "baseline_results.csv", index=False)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_seconds": round(time.perf_counter() - t0_all, 2),
        "peak_process_rss_mb": round(peak_rss_mb, 2),
        "models": full_results,
    }
    (res_dir / "baseline_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_baseline_report(summary, res_dir / "baseline_report.md")
    return summary


def _write_baseline_report(summary: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Phase 6: Baseline Model Benchmark Report",
        "",
        f"**Generated:** {summary['generated_at']}  ",
        f"**Total Runtime:** {summary['total_seconds']}s | **Peak RSS:** {summary['peak_process_rss_mb']} MB  ",
        "**Protocol:** Hyperparameters and F1 decision thresholds calibrated strictly on `val` (`Oct 25–31`); evaluated frozen on customer-disjoint `test_clean` (`Nov 1–30` non-outage) and `test_outage`.",
        "",
        "## 1. Overall `test_clean` Performance (320,000 Prefixes, 10.51% Positive Rate)",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | Fit (s) | Inf (ms/1k) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in summary["models"].items():
        m = info["test_clean_metrics"]
        lines.append(
            f"| `{name}` | **{m['pr_auc']:.4f}** | {m['roc_auc']:.4f} | **{m['f1']:.4f}** | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['accuracy']:.4f} | {m['brier_score']:.4f} | "
            f"{info['fit_seconds']:.2f} | {info['inference_ms_per_1k_prefixes']:.3f} |"
        )
    lines.extend([
        "",
        "## 2. Early Prediction Performance Across Completion Stages (`test_clean` PR-AUC / F1)",
        "",
        "| Model | 20% PR-AUC (F1) | 40% PR-AUC (F1) | 60% PR-AUC (F1) | 80% PR-AUC (F1) |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, info in summary["models"].items():
        bc = info["test_clean_by_completion"]
        cells = [f"{bc[s]['pr_auc']:.4f} ({bc[s]['f1']:.4f})" for s in ("20%", "40%", "60%", "80%")]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines.extend([
        "",
        "## 3. Outage Sensitivity (`test_outage`: 80,000 Prefixes, 1.57% Positive Rate)",
        "",
        "| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, info in summary["models"].items():
        m = info["test_outage_metrics"]
        lines.append(
            f"| `{name}` | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['f1']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} |"
        )
    out_md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    train_and_evaluate_baselines()
