"""Phase 2: Causal Feature Optimization, Collinearity Audit, and Controlled Feature Ablations.

STRICT ANTI-LEAKAGE RULES:
1. Operates ONLY on `train` (Oct 01-24) and `val` (Oct 25-31) during Phases 2-6.
2. Uses zero future events (`t > t_k`) and excludes `completion_ratio`.
3. Categorical Bayesian smoothed conversion priors use 5-fold user-disjoint OOF inside `train`,
   and full-`train` smoothed priors for `val` (and frozen `test` in Phase 7).
4. RobustScaler / StandardScaler fitted strictly on `train`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from src.feature_engineering.feature_validation import ALL_FEATURE_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
FEAT_DIR = PROJECT_ROOT / "datasets" / "processed" / "features"
OPT_FEAT_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v2"
OPT_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization"
OPT_RESULTS_DIR = PROJECT_ROOT / "results" / "optimization"


NEW_SEQUENCE_FEATURES = [
    "cart_mean_price",
    "cart_max_price",
    "cart_vs_session_price_ratio",
    "max_prod_cum_freq",
    "mean_prod_cum_freq",
    "last_prod_cum_freq",
    "cart_prod_cum_freq_max",
    "cart_prod_cum_freq_mean",
    "is_last_cart_on_repeat_prod",
    "first_cart_rel_pos",
    "last_cart_rel_pos",
    "cart_span_ratio",
    "tail3_cart_count",
    "tail3_cart_ratio",
    "tail5_cart_count",
    "tail3_max_prod_freq",
    "cart_to_view_decay_60s",
    "cart_to_view_decay_300s",
    "view_decay_1800s",
    "cat1_switch_count",
    "cat1_switch_rate",
    "cat2_switch_rate",
    "brand_switch_rate",
    "cat1_hhi",
    "brand_hhi",
    "last3_mean_dt",
    "last_to_mean_dt_ratio",
    "dt_cv",
    "zero_dt_ratio",
    "price_cv",
    "price_range_ratio",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "last_cat_l1_id",
    "last_cat_l2_id",
    "last_brand_id",
    "dom_cat_l1_id",
    "last_cat_is_unknown",
    "last_brand_is_unknown",
]

PRIOR_FEATURES = [
    "prior_cat_l1_last",
    "prior_cat_l1_dom",
    "prior_cat_l2_last",
    "prior_brand_last",
    "prior_event_combo_last",
]


def _extract_raw_causal_extensions(pdf: pd.DataFrame, base_df: pd.DataFrame) -> pd.DataFrame:
    """Compute vectorized-per-row causal sequential, timing, concentration & category features."""
    n = len(pdf)
    out = {col: np.zeros(n, dtype=np.float32) for col in NEW_SEQUENCE_FEATURES}

    ev_col = pdf["seq_event_ids"].tolist()
    c1_col = pdf["seq_cat_l1_ids"].tolist()
    c2_col = pdf["seq_cat_l2_ids"].tolist()
    br_col = pdf["seq_brand_ids"].tolist()
    pr_col = pdf["seq_prices"].tolist()
    zp_col = pdf["seq_is_zero_price"].tolist()
    dt_col = pdf["seq_inter_event_sec"].tolist()
    pf_col = pdf["seq_prod_cum_freq"].tolist()
    ts_arr = pdf["prediction_ts_epoch"].to_numpy(dtype=np.float64)

    mean_nz_price = base_df["mean_nonzero_price"].to_numpy(dtype=np.float64)
    min_nz_price = base_df["min_nonzero_price"].to_numpy(dtype=np.float64)
    max_nz_price = base_df["max_nonzero_price"].to_numpy(dtype=np.float64)
    std_nz_price = base_df["std_nonzero_price"].to_numpy(dtype=np.float64)
    mean_dt_base = base_df["mean_inter_event_sec"].to_numpy(dtype=np.float64)
    std_dt_base = base_df["std_inter_event_sec"].to_numpy(dtype=np.float64)
    last_dt_base = base_df["last_inter_event_sec"].to_numpy(dtype=np.float64)
    c_dec_60 = base_df["cart_decay_60s"].to_numpy(dtype=np.float64)
    c_dec_300 = base_df["cart_decay_300s"].to_numpy(dtype=np.float64)
    v_dec_60 = base_df["view_decay_60s"].to_numpy(dtype=np.float64)
    v_dec_300 = base_df["view_decay_300s"].to_numpy(dtype=np.float64)

    # Vectorized calendar features from prediction_ts_epoch
    dts_utc = pd.to_datetime(ts_arr, unit="s", utc=True)
    dow = dts_utc.dayofweek.to_numpy(dtype=np.float64)
    angles = 2.0 * math.pi * dow / 7.0
    out["day_of_week_sin"] = np.sin(angles).astype(np.float32)
    out["day_of_week_cos"] = np.cos(angles).astype(np.float32)
    out["is_weekend"] = (dow >= 5).astype(np.float32)

    # Vectorized ratios from base_df
    out["cart_to_view_decay_60s"] = (c_dec_60 / (v_dec_60 + 0.05)).astype(np.float32)
    out["cart_to_view_decay_300s"] = (c_dec_300 / (v_dec_300 + 0.05)).astype(np.float32)
    out["last_to_mean_dt_ratio"] = ((last_dt_base + 1.0) / (mean_dt_base + 1.0)).astype(np.float32)
    out["dt_cv"] = (std_dt_base / (mean_dt_base + 1.0)).astype(np.float32)
    out["price_cv"] = (std_nz_price / (mean_nz_price + 1.0)).astype(np.float32)
    out["price_range_ratio"] = ((max_nz_price - min_nz_price) / (mean_nz_price + 1.0)).astype(np.float32)

    for i in range(n):
        ev = np.asarray(ev_col[i], dtype=np.int32)
        c1 = np.asarray(c1_col[i], dtype=np.int32)
        c2 = np.asarray(c2_col[i], dtype=np.int32)
        br = np.asarray(br_col[i], dtype=np.int32)
        pr = np.asarray(pr_col[i], dtype=np.float64)
        zp = np.asarray(zp_col[i], dtype=np.int32)
        dt = np.asarray(dt_col[i], dtype=np.float64)
        pf = np.asarray(pf_col[i], dtype=np.float64)
        k = len(ev)

        # Product cumulative frequencies
        out["max_prod_cum_freq"][i] = float(pf.max())
        out["mean_prod_cum_freq"][i] = float(pf.mean())
        out["last_prod_cum_freq"][i] = float(pf[-1])
        out["tail3_max_prod_freq"][i] = float(pf[-min(3, k):].max())

        # Cart-specific causal trajectory signals
        cart_mask = ev == 2
        if cart_mask.any():
            c_idx = np.flatnonzero(cart_mask)
            c_pr = pr[(cart_mask) & (zp == 0) & (pr > 0.0)]
            if len(c_pr) > 0:
                c_mean = float(c_pr.mean())
                out["cart_mean_price"][i] = c_mean
                out["cart_max_price"][i] = float(c_pr.max())
                out["cart_vs_session_price_ratio"][i] = float(c_mean / (mean_nz_price[i] + 1.0)) if mean_nz_price[i] > 0 else 1.0
            c_pf = pf[cart_mask]
            out["cart_prod_cum_freq_max"][i] = float(c_pf.max())
            out["cart_prod_cum_freq_mean"][i] = float(c_pf.mean())
            out["first_cart_rel_pos"][i] = float((c_idx[0] + 1) / k)
            out["last_cart_rel_pos"][i] = float((c_idx[-1] + 1) / k)
            out["cart_span_ratio"][i] = float((c_idx[-1] - c_idx[0]) / max(1, k - 1))
        else:
            out["first_cart_rel_pos"][i] = 1.5
            out["last_cart_rel_pos"][i] = -0.5

        out["is_last_cart_on_repeat_prod"][i] = 1.0 if (ev[-1] == 2 and pf[-1] >= 2.0) else 0.0

        t3 = ev[-min(3, k):]
        t5 = ev[-min(5, k):]
        t3_c = float((t3 == 2).sum())
        out["tail3_cart_count"][i] = t3_c
        out["tail3_cart_ratio"][i] = t3_c / float(len(t3))
        out["tail5_cart_count"][i] = float((t5 == 2).sum())

        # View 1800s exponential decay from cumulative inter-event elapsed times
        view_mask = ev == 1
        if view_mask.any():
            if k >= 2:
                # dt[1:] holds deltas between step t-1 and step t
                rev_cum = np.zeros(k, dtype=np.float64)
                if k > 1:
                    dts_pos = np.maximum(0.0, dt[1:])
                    rev_cum[:-1] = np.cumsum(dts_pos[::-1])[::-1]
                out["view_decay_1800s"][i] = float(np.exp(-rev_cum[view_mask] / 1800.0).sum())
            else:
                out["view_decay_1800s"][i] = 1.0

        # Switching & HHI concentration
        if k >= 2:
            denom = float(k - 1)
            c1_sw = int((c1[1:] != c1[:-1]).sum())
            c2_sw = int((c2[1:] != c2[:-1]).sum())
            br_sw = int((br[1:] != br[:-1]).sum())
            out["cat1_switch_count"][i] = float(c1_sw)
            out["cat1_switch_rate"][i] = float(c1_sw / denom)
            out["cat2_switch_rate"][i] = float(c2_sw / denom)
            out["brand_switch_rate"][i] = float(br_sw / denom)

            dts_nz = np.maximum(0.0, dt[1:])
            out["last3_mean_dt"][i] = float(dts_nz[-min(3, len(dts_nz)):].mean())
            out["zero_dt_ratio"][i] = float((dts_nz <= 1.0).mean())

        _, c1_counts = np.unique(c1, return_counts=True)
        _, br_counts = np.unique(br, return_counts=True)
        out["cat1_hhi"][i] = float(np.sum((c1_counts / float(k)) ** 2))
        out["brand_hhi"][i] = float(np.sum((br_counts / float(k)) ** 2))

        # Dominant & last categorical IDs (integer tokens from train vocab)
        uniq_c1, cnt_c1 = np.unique(c1, return_counts=True)
        out["dom_cat_l1_id"][i] = float(uniq_c1[int(np.argmax(cnt_c1))])
        out["last_cat_l1_id"][i] = float(c1[-1])
        out["last_cat_l2_id"][i] = float(c2[-1])
        out["last_brand_id"][i] = float(br[-1])
        out["last_cat_is_unknown"][i] = 1.0 if int(c1[-1]) <= 1 else 0.0
        out["last_brand_is_unknown"][i] = 1.0 if int(br[-1]) <= 1 else 0.0

    return pd.DataFrame(out)


def _smoothed_prior_map(
    keys: np.ndarray,
    targets: np.ndarray,
    global_mean: float,
    smoothing: float = 200.0,
) -> dict[int, float]:
    df = pd.DataFrame({"k": keys, "y": targets})
    grp = df.groupby("k", sort=False)["y"].agg(["sum", "count"])
    smoothed = (grp["sum"] + smoothing * global_mean) / (grp["count"] + smoothing)
    return {int(idx): float(val) for idx, val in smoothed.items()}


def fit_and_apply_priors(
    tr_df: pd.DataFrame,
    other_dfs: dict[str, pd.DataFrame],
    smoothing: float = 200.0,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    """Compute strictly leakage-free smoothed target priors (5-fold user-grouped OOF for train)."""
    y_tr = tr_df["target"].to_numpy(dtype=np.float64)
    global_mean = float(y_tr.mean())
    users_tr = tr_df["user_id"].to_numpy(dtype=np.int64)
    folds = (users_tr % 5).astype(int)

    combo_tr = (tr_df["last_cat_l1_id"].to_numpy(dtype=np.int64) * 10 + tr_df["last_event_is_cart"].to_numpy(dtype=np.int64))
    tr_keys = {
        "prior_cat_l1_last": tr_df["last_cat_l1_id"].to_numpy(dtype=np.int64),
        "prior_cat_l1_dom": tr_df["dom_cat_l1_id"].to_numpy(dtype=np.int64),
        "prior_cat_l2_last": tr_df["last_cat_l2_id"].to_numpy(dtype=np.int64),
        "prior_brand_last": tr_df["last_brand_id"].to_numpy(dtype=np.int64),
        "prior_event_combo_last": combo_tr,
    }

    for pname, key_arr in tr_keys.items():
        oof = np.full(len(tr_df), global_mean, dtype=np.float32)
        for f in range(5):
            in_mask = folds != f
            out_mask = folds == f
            pmap = _smoothed_prior_map(key_arr[in_mask], y_tr[in_mask], global_mean, smoothing=smoothing)
            oof[out_mask] = np.array([pmap.get(int(k), global_mean) for k in key_arr[out_mask]], dtype=np.float32)
        tr_df[pname] = oof

    # Fit final prior maps on full train split and apply frozen to val / test splits
    full_maps: dict[str, dict[int, float]] = {}
    for pname, key_arr in tr_keys.items():
        pmap = _smoothed_prior_map(key_arr, y_tr, global_mean, smoothing=smoothing)
        full_maps[pname] = pmap

    out_others: dict[str, pd.DataFrame] = {}
    for sname, df in other_dfs.items():
        df_c = df.copy()
        combo_s = (df_c["last_cat_l1_id"].to_numpy(dtype=np.int64) * 10 + df_c["last_event_is_cart"].to_numpy(dtype=np.int64))
        s_keys = {
            "prior_cat_l1_last": df_c["last_cat_l1_id"].to_numpy(dtype=np.int64),
            "prior_cat_l1_dom": df_c["dom_cat_l1_id"].to_numpy(dtype=np.int64),
            "prior_cat_l2_last": df_c["last_cat_l2_id"].to_numpy(dtype=np.int64),
            "prior_brand_last": df_c["last_brand_id"].to_numpy(dtype=np.int64),
            "prior_event_combo_last": combo_s,
        }
        for pname, k_arr in s_keys.items():
            pmap = full_maps[pname]
            df_c[pname] = np.array([pmap.get(int(k), global_mean) for k in k_arr], dtype=np.float32)
        out_others[sname] = df_c

    prior_artifact = {"global_mean": global_mean, "smoothing": smoothing, "maps": full_maps}
    return tr_df, out_others, prior_artifact


def build_raw_v2_split(split_name: str) -> pd.DataFrame:
    """Build unscaled base_62 + NEW_SEQUENCE_FEATURES dataframe for one split."""
    pdf = pd.read_parquet(
        SEQ_DIR / f"{split_name}_prefixes.parquet",
        columns=[
            "session_id", "user_id", "target", "completion_ratio", "prefix_len",
            "prediction_ts_epoch", "seq_event_ids", "seq_cat_l1_ids", "seq_cat_l2_ids",
            "seq_brand_ids", "seq_prices", "seq_is_zero_price", "seq_inter_event_sec",
            "seq_prod_cum_freq",
        ],
    )
    base_df = pd.read_parquet(FEAT_DIR / f"{split_name}_features.parquet")
    assert len(pdf) == len(base_df)
    ext_df = _extract_raw_causal_extensions(pdf, base_df)
    merged = pd.concat([base_df.reset_index(drop=True), ext_df.reset_index(drop=True)], axis=1)
    assert "completion_ratio" in merged.columns
    assert int(merged.isna().sum().sum()) == 0
    return merged


def run_phase2_feature_optimization() -> dict[str, Any]:
    t0 = time.perf_counter()
    OPT_FEAT_DIR.mkdir(parents=True, exist_ok=True)
    OPT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OPT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 2: CAUSAL FEATURE ENGINEERING & SELECTION (TRAIN + VAL ONLY) ===", flush=True)
    tr_raw = build_raw_v2_split("train")
    va_raw = build_raw_v2_split("val")

    tr_v2, others_v2, prior_art = fit_and_apply_priors(tr_raw, {"val": va_raw}, smoothing=200.0)
    va_v2 = others_v2["val"]

    all_v2_cols = [*ALL_FEATURE_COLS, *NEW_SEQUENCE_FEATURES, *PRIOR_FEATURES]
    assert "completion_ratio" not in all_v2_cols
    assert len(all_v2_cols) == len(set(all_v2_cols)), "Duplicate column names detected"
    print(f"Constructed {len(all_v2_cols)} causal candidate features (62 original + {len(all_v2_cols) - 62} new).", flush=True)

    # Save unscaled train & val v2 matrices + prior artifact
    tr_v2.to_parquet(OPT_FEAT_DIR / "train_features_v2.parquet", index=False)
    va_v2.to_parquet(OPT_FEAT_DIR / "val_features_v2.parquet", index=False)
    joblib.dump(prior_art, OPT_CKPT_DIR / "train_categorical_priors.joblib")

    # Fit train-only RobustScaler for all_v2_cols
    scaler_v2 = RobustScaler()
    X_tr_unscaled = tr_v2[all_v2_cols].to_numpy(dtype=np.float32)
    X_va_unscaled = va_v2[all_v2_cols].to_numpy(dtype=np.float32)
    X_tr_scaled = np.clip(scaler_v2.fit_transform(X_tr_unscaled), -20.0, 20.0).astype(np.float32)
    X_va_scaled = np.clip(scaler_v2.transform(X_va_unscaled), -20.0, 20.0).astype(np.float32)
    joblib.dump(scaler_v2, OPT_CKPT_DIR / "tabular_scaler_v2.joblib")

    tr_scaled_df = pd.DataFrame(X_tr_scaled, columns=all_v2_cols)
    va_scaled_df = pd.DataFrame(X_va_scaled, columns=all_v2_cols)
    tr_scaled_df["target"] = tr_v2["target"].to_numpy(dtype=np.int64)
    va_scaled_df["target"] = va_v2["target"].to_numpy(dtype=np.int64)
    tr_scaled_df["completion_ratio"] = tr_v2["completion_ratio"].to_numpy(dtype=np.float64)
    va_scaled_df["completion_ratio"] = va_v2["completion_ratio"].to_numpy(dtype=np.float64)
    tr_scaled_df.to_parquet(OPT_FEAT_DIR / "train_features_v2_scaled.parquet", index=False)
    va_scaled_df.to_parquet(OPT_FEAT_DIR / "val_features_v2_scaled.parquet", index=False)

    y_tr = tr_v2["target"].to_numpy(dtype=int)
    y_va = va_v2["target"].to_numpy(dtype=int)

    # 1. Redundancy & Correlation Audit on Train (80k subsample for MI speed)
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(tr_v2), size=min(80000, len(tr_v2)), replace=False)
    mi_vals = mutual_info_classif(X_tr_unscaled[sub_idx], y_tr[sub_idx], random_state=42)
    mi_map = {col: float(m) for col, m in zip(all_v2_cols, mi_vals)}

    corr_mat = np.abs(np.corrcoef(X_tr_unscaled[sub_idx], rowvar=False))
    np.fill_diagonal(corr_mat, 0.0)
    high_corr_pairs: list[dict[str, Any]] = []
    redundant_drop: set[str] = set()
    for i in range(len(all_v2_cols)):
        for j in range(i + 1, len(all_v2_cols)):
            cval = float(corr_mat[i, j]) if not np.isnan(corr_mat[i, j]) else 0.0
            if cval >= 0.94:
                c1, c2 = all_v2_cols[i], all_v2_cols[j]
                high_corr_pairs.append({"feat_a": c1, "feat_b": c2, "abs_r": round(cval, 4)})
                # Mark the lower-MI feature as redundant candidate
                drop_cand = c2 if mi_map[c1] >= mi_map[c2] else c1
                redundant_drop.add(drop_cand)

    low_info = [c for c in all_v2_cols if mi_map[c] < 0.0001 and float(np.std(X_tr_unscaled[:, all_v2_cols.index(c)])) > 0]

    # 2. Controlled Feature Ablation on LightGBM (TRAIN -> VAL ONLY)
    base_res = json.loads((PROJECT_ROOT / "results" / "baseline_results.json").read_text(encoding="utf-8"))
    bp = base_res["models"]["lightgbm"]["best_params"]

    def _lgb_eval(cols: list[str], label: str) -> tuple[dict[str, Any], lgb.LGBMClassifier]:
        def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
            return ("pr_auc", float(average_precision_score(yt, yp)), True)

        clf = lgb.LGBMClassifier(
            n_estimators=500,
            num_leaves=int(bp["num_leaves"]),
            learning_rate=float(bp["learning_rate"]),
            min_child_samples=int(bp["min_child_samples"]),
            subsample=float(bp["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(bp["colsample_bytree"]),
            scale_pos_weight=1.0,  # Calibrated unweighted log-loss for clean ranking + probability accuracy
            metric="None",
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        t_fit = time.perf_counter()
        clf.fit(
            tr_v2[cols].to_numpy(dtype=np.float32), y_tr,
            eval_set=[(va_v2[cols].to_numpy(dtype=np.float32), y_va)],
            eval_metric=_pr,
            callbacks=[lgb.early_stopping(35, first_metric_only=True, verbose=False)],
        )
        fit_s = round(time.perf_counter() - t_fit, 2)
        p_va = clf.predict_proba(va_v2[cols].to_numpy(dtype=np.float32))[:, 1]
        pr_val = float(average_precision_score(y_va, p_va))
        roc_val = float(roc_auc_score(y_va, p_va))
        print(f"  [{label:26s}] n_feats={len(cols):3d} | val PR-AUC={pr_val:.5f} | val ROC-AUC={roc_val:.5f} | {fit_s:.1f}s", flush=True)
        return {
            "label": label,
            "n_features": len(cols),
            "val_pr_auc": round(pr_val, 6),
            "val_roc_auc": round(roc_val, 6),
            "best_iteration": int(clf.best_iteration_ or 0),
            "fit_seconds": fit_s,
        }, clf

    # Candidate feature sets
    f0_cols = list(ALL_FEATURE_COLS)
    f1_nonred_orig = [c for c in ALL_FEATURE_COLS if c not in redundant_drop]
    f2_all_v2 = list(all_v2_cols)
    f3_nonred_v2 = [c for c in all_v2_cols if c not in redundant_drop]

    ablation_rows = []
    res_f0, _ = _lgb_eval(f0_cols, "F0_original_62")
    res_f1, _ = _lgb_eval(f1_nonred_orig, "F1_orig_pruned_collinear")
    res_f2, clf_v2 = _lgb_eval(f2_all_v2, "F2_expanded_causal_all")
    res_f3, _ = _lgb_eval(f3_nonred_v2, "F3_expanded_nonredundant")
    ablation_rows.extend([res_f0, res_f1, res_f2, res_f3])

    # Validation permutation importance on F2 (on 60k val subsample)
    va_sub = rng.choice(len(va_v2), size=min(60000, len(va_v2)), replace=False)
    perm = permutation_importance(
        clf_v2,
        va_v2[f2_all_v2].to_numpy(dtype=np.float32)[va_sub],
        y_va[va_sub],
        scoring="average_precision",
        n_repeats=3,
        random_state=42,
        n_jobs=2,
    )
    perm_df = pd.DataFrame({
        "feature": f2_all_v2,
        "train_mi": [mi_map[c] for c in f2_all_v2],
        "val_perm_pr_drop": perm.importances_mean,
        "lgb_gain_split": clf_v2.booster_.feature_importance(importance_type="gain"),
    }).sort_values("val_perm_pr_drop", ascending=False)

    # Select features with non-negative permutation importance or top 80
    keep_top = perm_df[(perm_df["val_perm_pr_drop"] > 0.0) | (perm_df["lgb_gain_split"] > 50.0)]["feature"].tolist()
    if len(keep_top) < 55:
        keep_top = perm_df.head(75)["feature"].tolist()
    # Preserve canonical ordering
    selected_cols = [c for c in all_v2_cols if c in set(keep_top)]
    res_f4, _ = _lgb_eval(selected_cols, "F4_val_selected_top")
    ablation_rows.append(res_f4)

    # Pick winning feature set strictly by val PR-AUC
    best_entry = max(ablation_rows, key=lambda r: r["val_pr_auc"])
    best_cols_map = {
        "F0_original_62": f0_cols,
        "F1_orig_pruned_collinear": f1_nonred_orig,
        "F2_expanded_causal_all": f2_all_v2,
        "F3_expanded_nonredundant": f3_nonred_v2,
        "F4_val_selected_top": selected_cols,
    }
    winning_cols = best_cols_map[best_entry["label"]]

    schema_v2 = {
        "all_v2_cols": all_v2_cols,
        "winning_feature_set_name": best_entry["label"],
        "selected_feature_cols": winning_cols,
        "redundant_dropped_candidates": sorted(redundant_drop),
        "high_corr_pairs": high_corr_pairs[:40],
        "ablation_results_val": ablation_rows,
        "top25_features": perm_df.head(25).to_dict(orient="records"),
        "bottom15_features": perm_df.tail(15).to_dict(orient="records"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (OPT_CKPT_DIR / "feature_schema_v2.json").write_text(json.dumps(schema_v2, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# Phase 2: Feature Optimization & Controlled Ablation Report",
        "",
        f"**Runtime:** {schema_v2['runtime_seconds']}s | **Splits Used:** Strictly `train` + `val` (zero `test` peeking)",
        f"**Candidate Features Built:** {len(all_v2_cols)} (`62` baseline + `{len(NEW_SEQUENCE_FEATURES)}` causal sequence/timing/concentration + `{len(PRIOR_FEATURES)}` 5-fold train-OOF Bayesian priors)",
        f"**Winning Feature Set (Val PR-AUC):** `{best_entry['label']}` (`{len(winning_cols)}` features, Val PR-AUC=`{best_entry['val_pr_auc']:.5f}`, Val ROC-AUC=`{best_entry['val_roc_auc']:.5f}`)",
        "",
        "## 1. Controlled Feature-Set Ablation (`LightGBM`, `train -> val`)",
        "",
        "| Feature Set | # Features | Val PR-AUC | Val ROC-AUC | Best Iter |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        lines.append(f"| `{r['label']}` | {r['n_features']} | {r['val_pr_auc']:.5f} | {r['val_roc_auc']:.5f} | {r['best_iteration']} |")
    lines += [
        "",
        "## 2. Top 20 Features by Validation Permutation PR-AUC Drop",
        "",
        "| Rank | Feature | Val Perm PR Drop | LightGBM Gain | Train MI |",
        "|---:|---|---:|---:|---:|",
    ]
    for idx, row in enumerate(perm_df.head(20).itertuples(index=False), start=1):
        lines.append(f"| {idx} | `{row.feature}` | {row.val_perm_pr_drop:.6f} | {row.lgb_gain_split:.1f} | {row.train_mi:.5f} |")
    lines += [
        "",
        f"## 3. High-Collinearity Pairs (`|r| >= 0.94`, {len(high_corr_pairs)} pairs found)",
        "",
    ]
    for p in high_corr_pairs[:20]:
        lines.append(f"- `{p['feat_a']}` ↔ `{p['feat_b']}` (`|r| = {p['abs_r']}`)")
    (OPT_RESULTS_DIR / "feature_ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return schema_v2


if __name__ == "__main__":
    run_phase2_feature_optimization()
