"""Phase 14 Ablation Experiment A: Causal Behavioural Feature Group Ablations (Train -> Val Only)."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation.phase14.statistical_tests import evaluate_full_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def partition_v3_features(v3_cols: list[str] | None = None) -> dict[str, list[str]]:
    """Deterministically partition all 125 v3_pruned_cols into 8 non-overlapping semantic groups."""
    if v3_cols is None:
        schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
        v3_cols = list(schema["v3_pruned_cols"])

    group_defs = {
        "1_basic_event_counts": {
            "log_prefix_len", "cart_to_view_ratio", "cart_share",
            "n_unique_products", "longest_cart_streak", "cart_rate_per_min",
        },
        "2_transitions_and_conversion": {
            "trans_c_to_v", "trans_c_to_c", "trans_v_to_v_rate", "trans_v_to_c_rate",
            "trans_c_to_v_rate", "same_prod_v_to_c", "same_prod_v_to_v", "same_brand_v_to_v",
        },
        "3_recency_and_temporal": {
            "prefix_duration_sec", "log_prefix_duration", "mean_inter_event_sec", "std_inter_event_sec",
            "median_inter_event_sec", "last_inter_event_sec", "first_inter_event_sec", "browsing_freq_per_min",
            "dwell_acceleration", "time_since_last_cart_sec", "hour_sin", "hour_cos",
            "cart_decay_60s", "cart_decay_1800s", "view_decay_60s", "view_decay_300s",
            "cart_to_view_decay_60s", "cart_to_view_decay_300s", "view_decay_1800s",
            "last3_mean_dt", "last_to_mean_dt_ratio", "dt_cv", "zero_dt_ratio",
            "day_of_week_sin", "day_of_week_cos", "is_weekend", "cart_decay_10s",
            "view_decay_10s", "dt_iqr", "min_inter_event_sec",
        },
        "4_product_repetition": {
            "repeated_events_total", "max_product_repeat_count", "product_exploration_diversity",
            "late_prod_revisit_ratio", "last_prod_repeat_count", "mean_prod_cum_freq",
            "cart_prod_cum_freq_max", "is_last_cart_on_repeat_prod", "tail3_max_prod_freq",
            "second_max_prod_freq", "prod_revisit_concentration",
        },
        "5_category_and_brand": {
            "n_unique_categories", "n_unique_brands", "category_diversity", "category_entropy",
            "missing_cat_ratio", "missing_brand_ratio", "cat1_switch_count", "cat1_switch_rate",
            "cat2_switch_rate", "brand_switch_rate", "cat1_hhi", "brand_hhi",
            "last_cat_l1_id", "last_cat_l2_id", "last_brand_id", "dom_cat_l1_id",
            "last_cat_is_unknown", "last_brand_is_unknown", "prior_cat_l1_last", "prior_cat_l1_dom",
            "prior_cat_l2_last", "prior_brand_last", "prior_event_combo_last",
            "last_cat_match_dom", "last_brand_match_dom",
        },
        "6_price_statistics": {
            "mean_nonzero_price", "min_nonzero_price", "max_nonzero_price", "std_nonzero_price",
            "zero_price_count", "zero_price_ratio", "last_price", "last_price_vs_mean_ratio",
            "price_trend_late_minus_early", "price_focus_shift_std", "cart_mean_price", "price_cv",
            "last_price_zscore_in_prefix", "cart_vs_last_price_ratio", "price_step_abs_mean",
        },
        "7_customer_history": {c for c in v3_cols if c.startswith("u_")},
        "8_session_progression": {
            "first_event_is_cart", "last2_cart_count", "first_cart_rel_pos", "last_cart_rel_pos",
            "cart_span_ratio", "tail3_cart_ratio", "tail5_cart_count",
            "views_after_last_cart", "views_before_first_cart", "last_ev_view_after_cart",
        },
    }

    groups = {k: [c for c in v3_cols if c in s] for k, s in group_defs.items()}
    covered = [c for g in groups.values() for c in g]
    if len(covered) != len(v3_cols) or len(set(covered)) != len(v3_cols):
        raise ValueError(f"Feature partition mismatch: covered={len(covered)}, unique={len(set(covered))}, expected={len(v3_cols)}")
    return groups


def _fit_lgb_ablation(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    feat_idx: list[int],
    is_rees: bool = True,
    seed: int = 42,
) -> tuple[dict[str, Any], float, float, int]:
    def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    X_tr_sub = X_tr[:, feat_idx]
    X_va_sub = X_va[:, feat_idx]
    tracemalloc.start()
    t0 = time.perf_counter()
    clf = lgb.LGBMClassifier(
        n_estimators=1000,
        num_leaves=95 if is_rees else 63,
        learning_rate=0.025 if is_rees else 0.03,
        min_child_samples=180 if is_rees else 100,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=min(0.9, max(0.65, 0.70 if len(feat_idx) > 10 else 1.0)),
        reg_alpha=2.0 if is_rees else 1.5,
        reg_lambda=8.0 if is_rees else 6.0,
        scale_pos_weight=1.0,
        metric="None",
        n_jobs=6,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(
        X_tr_sub,
        y_tr,
        eval_set=[(X_va_sub, y_va)],
        eval_metric=_pr,
        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
    )
    p_va = clf.predict_proba(X_va_sub)[:, 1]
    fit_s = round(time.perf_counter() - t0, 2)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    metrics = evaluate_full_metrics(y_va, p_va)
    best_it = int(clf.best_iteration_ or clf.n_estimators)
    return metrics, fit_s, round(peak_bytes / (1024.0 * 1024.0), 2), best_it


def _with_deltas(metrics: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    d_pr = metrics["val_pr_auc"] - base["val_pr_auc"]
    d_roc = metrics["val_roc_auc"] - base["val_roc_auc"]
    d_f1 = metrics["val_f1_opt"] - base["val_f1_opt"]
    d_bri = metrics["val_brier"] - base["val_brier"]
    return {
        **metrics,
        "delta_pr_auc_abs": round(float(d_pr), 6),
        "delta_pr_auc_pct": round(100.0 * float(d_pr) / max(base["val_pr_auc"], 1e-9), 3),
        "delta_roc_auc_abs": round(float(d_roc), 6),
        "delta_roc_auc_pct": round(100.0 * float(d_roc) / max(base["val_roc_auc"], 1e-9), 3),
        "delta_f1_abs": round(float(d_f1), 6),
        "delta_brier_abs": round(float(d_bri), 6),
    }


def run_feature_ablation(
    rees_v3_dir: Path = REES_V3_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    out_dir: Path = P14_OUT_DIR,
) -> dict[str, Any]:
    """Run leave-one-group-out & basic-only feature ablations strictly on train -> val."""
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = list(schema["v3_pruned_cols"])
    groups = partition_v3_features(feat_cols)
    col_to_idx = {c: i for i, c in enumerate(feat_cols)}

    print("=== PHASE 14 ABLATION A: FEATURE ENGINEERING (REES46 TRAIN -> VAL) ===", flush=True)
    tr_df = pd.read_parquet(rees_v3_dir / "train_features_v3.parquet", columns=["target", *feat_cols])
    va_df = pd.read_parquet(rees_v3_dir / "val_features_v3.parquet", columns=["target", *feat_cols])
    X_tr = tr_df[feat_cols].to_numpy(dtype=np.float32)
    y_tr = tr_df["target"].to_numpy(dtype=int)
    X_va = va_df[feat_cols].to_numpy(dtype=np.float32)
    y_va = va_df["target"].to_numpy(dtype=int)

    configs: list[tuple[str, str, list[str]]] = [
        ("full_125_features", "Full 125-feature V3 model (baseline)", feat_cols),
        ("basic_event_counts_only", "Basic event counts only (6 features)", groups["1_basic_event_counts"]),
        ("wo_transitions", "Without transition/conversion ratios", [c for c in feat_cols if c not in groups["2_transitions_and_conversion"]]),
        ("wo_temporal", "Without recency & temporal features", [c for c in feat_cols if c not in groups["3_recency_and_temporal"]]),
        ("wo_product_repetition", "Without product repetition features", [c for c in feat_cols if c not in groups["4_product_repetition"]]),
        ("wo_category_brand", "Without category & brand features", [c for c in feat_cols if c not in groups["5_category_and_brand"]]),
        ("wo_price", "Without price statistics features", [c for c in feat_cols if c not in groups["6_price_statistics"]]),
        ("wo_customer_history", "Without 7d customer history features", [c for c in feat_cols if c not in groups["7_customer_history"]]),
        ("wo_session_progression", "Without session progression & prefix position", [c for c in feat_cols if c not in groups["8_session_progression"]]),
    ]

    rees_results: list[dict[str, Any]] = []
    base_metrics: dict[str, Any] | None = None
    for cid, desc, cols_sub in configs:
        idx_sub = [col_to_idx[c] for c in cols_sub]
        m, fit_s, mem_mb, best_it = _fit_lgb_ablation(X_tr, y_tr, X_va, y_va, idx_sub, is_rees=True, seed=42)
        if base_metrics is None:
            base_metrics = m
        row = {
            "config_id": cid,
            "description": desc,
            "n_features": len(idx_sub),
            "fit_seconds": fit_s,
            "peak_mem_mb": mem_mb,
            "best_iteration": best_it,
            "metrics": _with_deltas(m, base_metrics),
        }
        rees_results.append(row)
        print(f"  [REES {cid:26s} | p={len(idx_sub):3d}] PR={m['val_pr_auc']:.5f} (d={row['metrics']['delta_pr_auc_abs']:+.5f}) ROC={m['val_roc_auc']:.5f} ({fit_s:.1f}s)", flush=True)

    del tr_df, va_df, X_tr, X_va

    # Retailrocket external replication feature ablation (101 native features, train -> val)
    print("=== PHASE 14 ABLATION A: FEATURE ENGINEERING (RETAILROCKET TRAIN -> VAL) ===", flush=True)
    rr_schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    rr_cols: list[str] = list(rr_schema["rr_native_cols"])
    rr_tr = pd.read_parquet(rr_proc_dir / "train_rr_features.parquet", columns=["target", *rr_cols])
    rr_va = pd.read_parquet(rr_proc_dir / "val_rr_features.parquet", columns=["target", *rr_cols])
    X_rr_tr = rr_tr[rr_cols].to_numpy(dtype=np.float32)
    y_rr_tr = rr_tr["target"].to_numpy(dtype=int)
    X_rr_va = rr_va[rr_cols].to_numpy(dtype=np.float32)
    y_rr_va = rr_va["target"].to_numpy(dtype=int)
    rr_idx_map = {c: i for i, c in enumerate(rr_cols)}

    rr_group_map = {g: [c for c in cs if c in rr_idx_map] for g, cs in groups.items() if any(c in rr_idx_map for c in cs)}
    rr_configs: list[tuple[str, str, list[str]]] = [
        ("rr_full_101_native", "Full 101 Retailrocket native features", rr_cols),
        ("rr_basic_only", "Basic event counts only", rr_group_map["1_basic_event_counts"]),
        ("rr_wo_transitions", "Without transitions", [c for c in rr_cols if c not in rr_group_map["2_transitions_and_conversion"]]),
        ("rr_wo_temporal", "Without recency & temporal features", [c for c in rr_cols if c not in rr_group_map["3_recency_and_temporal"]]),
        ("rr_wo_product_repetition", "Without product repetition features", [c for c in rr_cols if c not in rr_group_map["4_product_repetition"]]),
        ("rr_wo_category_local", "Without local category & priors", [c for c in rr_cols if c not in rr_group_map["5_category_and_brand"]]),
        ("rr_wo_customer_history", "Without 7d customer history", [c for c in rr_cols if c not in rr_group_map["7_customer_history"]]),
        ("rr_wo_session_progression", "Without session progression", [c for c in rr_cols if c not in rr_group_map["8_session_progression"]]),
    ]

    rr_results: list[dict[str, Any]] = []
    rr_base: dict[str, Any] | None = None
    for cid, desc, cols_sub in rr_configs:
        idx_sub = [rr_idx_map[c] for c in cols_sub]
        m, fit_s, mem_mb, best_it = _fit_lgb_ablation(X_rr_tr, y_rr_tr, X_rr_va, y_rr_va, idx_sub, is_rees=False, seed=42)
        if rr_base is None:
            rr_base = m
        row = {
            "config_id": cid,
            "description": desc,
            "n_features": len(idx_sub),
            "fit_seconds": fit_s,
            "peak_mem_mb": mem_mb,
            "best_iteration": best_it,
            "metrics": _with_deltas(m, rr_base),
        }
        rr_results.append(row)
        print(f"  [RR   {cid:26s} | p={len(idx_sub):3d}] PR={m['val_pr_auc']:.5f} (d={row['metrics']['delta_pr_auc_abs']:+.5f}) ROC={m['val_roc_auc']:.5f} ({fit_s:.1f}s)", flush=True)

    out = {
        "evaluation_scope": "train_to_val_only_zero_test_access",
        "feature_groups_125": {k: {"count": len(v), "features": v} for k, v in groups.items()},
        "rees46_feature_ablation": rees_results,
        "retailrocket_feature_ablation": rr_results,
    }
    (out_dir / "feature_ablation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
