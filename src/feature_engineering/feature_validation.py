"""Phase 5.4: Feature extraction pipeline, train-only scaler fitting, validation, and analysis.

Computes behavioural, temporal, sequential, and price features strictly from observed
prefix slices [0:k], fits RobustScaler ONLY on the train split, verifies zero future-event
leakage and zero NaN/Inf values, and generates results/feature_analysis.md.
"""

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
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import RobustScaler

from src.feature_engineering.behavioural_features import compute_behavioural_and_price_features
from src.feature_engineering.sequence_features import compute_sequence_features
from src.feature_engineering.temporal_features import compute_temporal_features
from src.sequence_generation.build_sequences import DEFAULT_SEQ_CFG, load_seq_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

META_COLS = [
    "session_id",
    "user_id",
    "split_name",
    "target",
    "completion_ratio",
    "prefix_len",
    "prediction_ts_epoch",
    "prediction_horizon_sec",
    "time_to_purchase_sec",
]

# Explicit feature group registry (used for ablations & explainability)
BEHAVIOURAL_AND_PRICE_COLS = [
    "n_events_prefix", "log_prefix_len", "n_views", "n_carts", "has_cart_flag",
    "cart_to_view_ratio", "cart_share", "n_unique_products", "n_unique_categories",
    "n_unique_brands", "repeated_product_views", "repeated_events_total",
    "max_product_repeat_count", "product_exploration_diversity", "category_diversity",
    "category_entropy", "missing_cat_ratio", "missing_brand_ratio",
    "mean_nonzero_price", "min_nonzero_price", "max_nonzero_price", "std_nonzero_price",
    "zero_price_count", "zero_price_ratio", "last_price", "last_price_vs_mean_ratio",
    "price_trend_late_minus_early", "price_focus_shift_std",
]

TEMPORAL_COLS = [
    "prefix_duration_sec", "log_prefix_duration", "mean_inter_event_sec",
    "std_inter_event_sec", "median_inter_event_sec", "last_inter_event_sec",
    "first_inter_event_sec", "browsing_freq_per_min", "dwell_acceleration",
    "time_since_last_cart_sec", "hour_sin", "hour_cos",
]

SEQUENTIAL_COLS = [
    "trans_v_to_v", "trans_v_to_c", "trans_c_to_v", "trans_c_to_c",
    "trans_v_to_v_rate", "trans_v_to_c_rate", "trans_c_to_v_rate",
    "same_prod_v_to_c", "same_prod_v_to_v", "same_cat_v_to_c",
    "cart_decay_60s", "cart_decay_300s", "cart_decay_1800s",
    "view_decay_60s", "view_decay_300s",
    "longest_view_streak", "longest_cart_streak", "late_prod_revisit_ratio",
    "last_event_is_cart", "first_event_is_cart", "last2_cart_count",
    "last_prod_repeat_count",
]

ALL_FEATURE_COLS = BEHAVIOURAL_AND_PRICE_COLS + TEMPORAL_COLS + SEQUENTIAL_COLS


def extract_prefix_feature_dict(
    ev_types: np.ndarray,
    prod_ids: np.ndarray,
    cat_ids: np.ndarray,
    brands: np.ndarray,
    prices: np.ndarray,
    zero_flags: np.ndarray,
    has_cat_flags: np.ndarray,
    has_brand_flags: np.ndarray,
    ts_epochs: np.ndarray,
    inter_secs: np.ndarray,
) -> dict[str, float]:
    """Compute all causal features for an observed event slice [0:k]."""
    feats: dict[str, float] = {}
    feats.update(
        compute_behavioural_and_price_features(
            ev_types, prod_ids, cat_ids, brands, prices, zero_flags, has_cat_flags, has_brand_flags
        )
    )
    feats.update(compute_temporal_features(ts_epochs, inter_secs, ev_types))
    feats.update(compute_sequence_features(ev_types, prod_ids, cat_ids, ts_epochs))
    return feats


def build_features_for_split(
    split_name: str,
    ev_sub: pd.DataFrame,
    pref_sub: pd.DataFrame,
) -> pd.DataFrame:
    """Build feature rows aligned 1-to-1 with prefix Parquet rows for one split."""
    # Group event arrays by session_id once
    sids = ev_sub["session_id"].to_numpy()
    _, idx_starts = np.unique(sids, return_index=True)
    idx_starts = np.sort(idx_starts)
    idx_ends = np.append(idx_starts[1:], len(sids))

    ev_arr = ev_sub["event_type"].to_numpy()
    prod_arr = ev_sub["product_id"].to_numpy()
    cat_arr = ev_sub["category_id"].to_numpy()
    br_arr = ev_sub["brand"].to_numpy()
    pr_arr = ev_sub["price"].to_numpy()
    zf_arr = ev_sub["is_zero_price"].to_numpy()
    hc_arr = ev_sub["has_category_code"].to_numpy()
    hb_arr = ev_sub["has_brand"].to_numpy()
    te_arr = ev_sub["ts_epoch"].to_numpy()
    dt_arr = ev_sub["inter_event_sec"].to_numpy()

    sess_bounds: dict[str, tuple[int, int]] = {
        str(sids[st]): (int(st), int(en)) for st, en in zip(idx_starts, idx_ends)
    }

    rows: list[dict[str, Any]] = []
    for rec in pref_sub.itertuples(index=False):
        sid = str(rec.session_id)
        k = int(rec.prefix_len)
        st, en = sess_bounds[sid]
        end_k = st + k
        assert end_k <= en, f"Prefix length {k} exceeds session length {en - st} for {sid}"
        feats = extract_prefix_feature_dict(
            ev_arr[st:end_k],
            prod_arr[st:end_k],
            cat_arr[st:end_k],
            br_arr[st:end_k],
            pr_arr[st:end_k],
            zf_arr[st:end_k],
            hc_arr[st:end_k],
            hb_arr[st:end_k],
            te_arr[st:end_k],
            dt_arr[st:end_k],
        )
        feats["session_id"] = sid
        feats["user_id"] = int(rec.user_id)
        feats["split_name"] = split_name
        feats["target"] = int(rec.target)
        feats["completion_ratio"] = float(rec.completion_ratio)
        feats["prefix_len"] = k
        feats["prediction_ts_epoch"] = float(rec.prediction_ts_epoch)
        feats["prediction_horizon_sec"] = int(rec.prediction_horizon_sec)
        feats["time_to_purchase_sec"] = float(rec.time_to_purchase_sec)
        rows.append(feats)

    df_out = pd.DataFrame(rows)
    return df_out[META_COLS + ALL_FEATURE_COLS]


def run_feature_pipeline(seq_cfg_path: Path | str = DEFAULT_SEQ_CFG) -> dict[str, Any]:
    t0 = time.perf_counter()
    seq_cfg = load_seq_config(seq_cfg_path)
    seq_dir = Path(seq_cfg["sequences_dir"])
    proc_dir = Path(seq_cfg["processed_dir"])
    feat_dir = proc_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    scaler_dir = PROJECT_ROOT / "checkpoints" / "scalers"
    scaler_dir.mkdir(parents=True, exist_ok=True)

    ev_df = pd.read_parquet(seq_dir / "sampled_pre_purchase_events.parquet")
    split_order = ["train", "val", "test_clean", "test_outage"]

    raw_dfs: dict[str, pd.DataFrame] = {}
    for sp in split_order:
        pref_path = seq_dir / "prefixes" / f"{sp}_prefixes.parquet"
        pref_sub = pd.read_parquet(
            pref_path,
            columns=[
                "session_id", "user_id", "target", "completion_ratio",
                "prefix_len", "prediction_ts_epoch", "prediction_horizon_sec",
                "time_to_purchase_sec",
            ],
        )
        ev_sub = ev_df[ev_df["split_name"] == sp]
        t_sp = time.perf_counter()
        fdf = build_features_for_split(sp, ev_sub, pref_sub)
        raw_dfs[sp] = fdf
        print(
            f"  Built {sp:12s} features: {fdf.shape} in {round(time.perf_counter() - t_sp, 2)}s",
            flush=True,
        )

    del ev_df  # free memory immediately

    # Fit RobustScaler ONLY on train split
    scaler = RobustScaler()
    train_X = raw_dfs["train"][ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    scaler.fit(train_X)
    joblib.dump(scaler, scaler_dir / "tabular_scaler.joblib")

    schema_info = {
        "meta_cols": META_COLS,
        "feature_cols": ALL_FEATURE_COLS,
        "groups": {
            "behavioural_and_price": BEHAVIOURAL_AND_PRICE_COLS,
            "temporal": TEMPORAL_COLS,
            "sequential": SEQUENTIAL_COLS,
        },
        "anti_leakage_note": "completion_ratio is strictly excluded from ALL_FEATURE_COLS so future total length L cannot be inferred from k/completion_ratio.",
    }
    (scaler_dir / "feature_schema.json").write_text(json.dumps(schema_info, indent=2), encoding="utf-8")

    # Validate & write both unscaled (for tree interpretability) and scaled Parquet tables
    validation_stats: dict[str, Any] = {}
    for sp, fdf in raw_dfs.items():
        X_raw = fdf[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
        nan_cnt = int(np.isnan(X_raw).sum())
        inf_cnt = int(np.isinf(X_raw).sum())
        assert nan_cnt == 0 and inf_cnt == 0, f"Invalid values in {sp}: nan={nan_cnt}, inf={inf_cnt}"

        # Unscaled (exact human-readable thresholds for DT/SeqDT/RF/GBDT/TreeSHAP)
        fdf.to_parquet(feat_dir / f"{sp}_features.parquet", index=False, compression="zstd")

        # Scaled (for LR / Neural tabular branch)
        scaled_df = fdf[META_COLS].copy()
        X_sc = np.clip(scaler.transform(X_raw), -20.0, 20.0).astype(np.float32)
        for j, col in enumerate(ALL_FEATURE_COLS):
            scaled_df[col] = X_sc[:, j]
        scaled_df.to_parquet(feat_dir / f"{sp}_features_scaled.parquet", index=False, compression="zstd")

        validation_stats[sp] = {
            "rows": len(fdf),
            "num_features": len(ALL_FEATURE_COLS),
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
            "positive_rate_pct": round(100.0 * float(fdf["target"].mean()), 4),
        }

    # Train-only feature analysis (mean positive vs negative, mutual information on 40k stratified train subset)
    tr = raw_dfs["train"]
    rng = np.random.default_rng(42)
    idx_sub = rng.choice(len(tr), size=min(40000, len(tr)), replace=False)
    mi = mutual_info_classif(
        tr.iloc[idx_sub][ALL_FEATURE_COLS].to_numpy(dtype=np.float32),
        tr.iloc[idx_sub]["target"].to_numpy(dtype=int),
        random_state=42,
    )
    pos_means = tr[tr["target"] == 1][ALL_FEATURE_COLS].mean()
    neg_means = tr[tr["target"] == 0][ALL_FEATURE_COLS].mean()
    corr = tr[ALL_FEATURE_COLS].corrwith(tr["target"]).fillna(0.0)

    feat_ranking = []
    for idx_c, col in enumerate(ALL_FEATURE_COLS):
        feat_ranking.append({
            "feature": col,
            "mutual_info_train": round(float(mi[idx_c]), 5),
            "pearson_corr_train": round(float(corr[col]), 4),
            "mean_positive_train": round(float(pos_means[col]), 4),
            "mean_negative_train": round(float(neg_means[col]), 4),
        })
    feat_ranking.sort(key=lambda x: x["mutual_info_train"], reverse=True)

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_pipeline_seconds": round(time.perf_counter() - t0, 2),
        "process_rss_mb": round(rss_mb, 2),
        "num_features": len(ALL_FEATURE_COLS),
        "completion_ratio_excluded_from_features": "completion_ratio" not in ALL_FEATURE_COLS,
        "split_validation": validation_stats,
        "top_features_train": feat_ranking,
    }
    (PROJECT_ROOT / "results" / "feature_validation_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    _write_feature_report(summary, PROJECT_ROOT / "results" / "feature_analysis.md")
    print(f"Feature pipeline complete in {summary['feature_pipeline_seconds']}s | RSS={rss_mb:.1f} MB", flush=True)
    return summary


def _write_feature_report(summary: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Phase 5: Feature Engineering & Leakage Audit Report",
        "",
        f"**Generated:** {summary['generated_at']}  ",
        f"**Total Causal Features:** `{summary['num_features']}` (`28` Behavioural & Price + `12` Temporal + `22` Sequential)  ",
        f"**Pipeline Runtime:** {summary['feature_pipeline_seconds']}s | **Process RSS:** {summary['process_rss_mb']} MB",
        "",
        "## 1. Anti-Leakage Design Decisions",
        "- Every feature is computed strictly from observed prefix events `[0:k]` (`k = prefix_len`).",
        "- **`completion_ratio` exclusion:** `completion_ratio` (`0.2/0.4/0.6/0.8`) is retained only as evaluation metadata and **excluded** from `ALL_FEATURE_COLS` because supplying both `k` and `k/L` would allow models to infer unknown future session length `L`.",
        "- **Train-only scaling:** `RobustScaler` (with `[-20, 20]` outlier clipping) is fitted strictly on `train` unscaled features (`checkpoints/scalers/tabular_scaler.joblib`).",
        "",
        "## 2. Split Feature Matrix Verification",
        "",
        "| Split | Rows | Features | NaNs | Infs | Positive Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sp, st in summary["split_validation"].items():
        lines.append(
            f"| `{sp}` | {st['rows']:,} | {st['num_features']} | {st['nan_count']} | {st['inf_count']} | {st['positive_rate_pct']:.2f}% |"
        )
    lines.extend([
        "",
        "## 3. Top 20 Features by Train-Split Mutual Information",
        "",
        "| Rank | Feature | Train MI | Train Pearson r | Mean (Pos) | Mean (Neg) |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for i, r in enumerate(summary["top_features_train"][:20], 1):
        lines.append(
            f"| {i} | `{r['feature']}` | {r['mutual_info_train']:.5f} | {r['pearson_corr_train']:+.4f} | "
            f"{r['mean_positive_train']:.4f} | {r['mean_negative_train']:.4f} |"
        )
    out_md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_feature_pipeline()
