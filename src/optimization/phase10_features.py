"""Phase 10.2: Advanced Causal Feature Discovery (Trailing User History + Prefix Signals).

STRICT ANTI-LEAKAGE RULES:
1. Prior user-session and prior user-event history strictly satisfies:
   `prior.session_end_ts < current.session_start_ts` within the SAME split (`val` users isolated from `train`).
2. Lookbacks use fixed trailing horizons (`24h`, `72h`, `7d`) for cross-split stationarity.
3. Feature selection, priors, and scalers fit strictly on `train` (with 5-fold user-OOF for priors)
   and evaluate on `val` only during Phases 10.2-10.5.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
SAMPLED_SESS = (PROJECT_ROOT / "datasets" / "processed" / "sequences" / "sampled_sessions.parquet").as_posix()
SAMPLED_EV = (PROJECT_ROOT / "datasets" / "processed" / "sequences" / "sampled_pre_purchase_events.parquet").as_posix()
SESS_GLOB = (PROJECT_ROOT / "datasets" / "processed" / "reconstructed_sessions" / "shard=*" / "sessions.parquet").as_posix()
EV_GLOB = (PROJECT_ROOT / "datasets" / "processed" / "sessionized_events" / "shard=*" / "events.parquet").as_posix()

V2_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v2"
V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
OPT_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization"
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"


USER_HISTORY_COLS = [
    "u_prior_24h_sessions",
    "u_prior_72h_sessions",
    "u_prior_7d_sessions",
    "u_hours_since_last_sess",
    "u_prior_7d_views",
    "u_prior_7d_carts",
    "u_prior_7d_purchases",
    "u_prior_24h_carts",
    "u_prior_24h_purchases",
    "u_prior_7d_purch_rate",
    "u_prior_7d_cart_to_view",
    "u_last_sess_had_cart",
    "u_last_sess_had_purch",
    "u_last_sess_n_events",
    "u_last_sess_duration_sec",
    "u_mean_prior_sess_events",
]

PREFIX_V3_EXT_COLS = [
    "views_after_last_cart",
    "views_before_first_cart",
    "last_ev_view_after_cart",
    "cart_rate_per_min",
    "cart_decay_10s",
    "view_decay_10s",
    "last_price_zscore_in_prefix",
    "cart_vs_last_price_ratio",
    "price_step_abs_mean",
    "dt_p25",
    "dt_p75",
    "dt_iqr",
    "min_inter_event_sec",
    "same_brand_v_to_c",
    "same_brand_v_to_v",
    "last_cat_match_dom",
    "last_brand_match_dom",
    "second_max_prod_freq",
    "prod_revisit_concentration",
    "u_prior_revisited_prod_cnt",
    "u_prior_carted_prod_match_cnt",
    "u_prior_purchased_prod_match_cnt",
    "u_prior_cat_match_cnt",
]


def extract_causal_session_history_table(split_name: str) -> pd.DataFrame:
    """Query DuckDB out-of-core for causal prior-session summaries strictly before session_start_ts."""
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='4GB'; SET threads=4;")

    df = con.execute(
        f"""
        WITH samp AS (
            SELECT session_id, user_id, split_name, session_start_ts
            FROM read_parquet('{SAMPLED_SESS}')
            WHERE split_name = '{split_name}'
        ),
        prior_all AS (
            SELECT
                s.session_id AS cur_session_id,
                EPOCH(s.session_start_ts) - EPOCH(p.session_end_ts) AS gap_sec,
                p.n_events,
                p.n_views,
                p.n_carts,
                p.n_purchases,
                p.duration_sec,
                p.is_purchase_session,
                ROW_NUMBER() OVER (PARTITION BY s.session_id ORDER BY p.session_end_ts DESC) AS rn
            FROM samp s
            JOIN read_parquet('{SESS_GLOB}') p
              ON s.user_id = p.user_id
             AND p.split_name = s.split_name
             AND p.session_end_ts < s.session_start_ts
             AND p.session_end_ts >= s.session_start_ts - INTERVAL '7 days'
        ),
        agg AS (
            SELECT
                cur_session_id AS session_id,
                SUM(CASE WHEN gap_sec <= 86400 THEN 1 ELSE 0 END) AS u_prior_24h_sessions,
                SUM(CASE WHEN gap_sec <= 259200 THEN 1 ELSE 0 END) AS u_prior_72h_sessions,
                COUNT(*) AS u_prior_7d_sessions,
                MIN(gap_sec) / 3600.0 AS u_hours_since_last_sess,
                SUM(n_views) AS u_prior_7d_views,
                SUM(n_carts) AS u_prior_7d_carts,
                SUM(n_purchases) AS u_prior_7d_purchases,
                SUM(CASE WHEN gap_sec <= 86400 THEN n_carts ELSE 0 END) AS u_prior_24h_carts,
                SUM(CASE WHEN gap_sec <= 86400 THEN n_purchases ELSE 0 END) AS u_prior_24h_purchases,
                AVG(n_events) AS u_mean_prior_sess_events,
                MAX(CASE WHEN rn = 1 THEN (n_carts > 0)::INT ELSE 0 END) AS u_last_sess_had_cart,
                MAX(CASE WHEN rn = 1 THEN is_purchase_session::INT ELSE 0 END) AS u_last_sess_had_purch,
                MAX(CASE WHEN rn = 1 THEN n_events ELSE 0 END) AS u_last_sess_n_events,
                MAX(CASE WHEN rn = 1 THEN duration_sec ELSE 0.0 END) AS u_last_sess_duration_sec
            FROM prior_all
            GROUP BY cur_session_id
        )
        SELECT
            s.session_id,
            COALESCE(a.u_prior_24h_sessions, 0) AS u_prior_24h_sessions,
            COALESCE(a.u_prior_72h_sessions, 0) AS u_prior_72h_sessions,
            COALESCE(a.u_prior_7d_sessions, 0) AS u_prior_7d_sessions,
            COALESCE(a.u_hours_since_last_sess, 168.0) AS u_hours_since_last_sess,
            COALESCE(a.u_prior_7d_views, 0) AS u_prior_7d_views,
            COALESCE(a.u_prior_7d_carts, 0) AS u_prior_7d_carts,
            COALESCE(a.u_prior_7d_purchases, 0) AS u_prior_7d_purchases,
            COALESCE(a.u_prior_24h_carts, 0) AS u_prior_24h_carts,
            COALESCE(a.u_prior_24h_purchases, 0) AS u_prior_24h_purchases,
            COALESCE(a.u_prior_7d_purchases * 1.0 / NULLIF(a.u_prior_7d_sessions, 0), 0.0) AS u_prior_7d_purch_rate,
            COALESCE(a.u_prior_7d_carts * 1.0 / NULLIF(a.u_prior_7d_views, 0), 0.0) AS u_prior_7d_cart_to_view,
            COALESCE(a.u_last_sess_had_cart, 0) AS u_last_sess_had_cart,
            COALESCE(a.u_last_sess_had_purch, 0) AS u_last_sess_had_purch,
            COALESCE(a.u_last_sess_n_events, 0) AS u_last_sess_n_events,
            COALESCE(a.u_last_sess_duration_sec, 0.0) AS u_last_sess_duration_sec,
            COALESCE(a.u_mean_prior_sess_events, 0.0) AS u_mean_prior_sess_events
        FROM samp s
        LEFT JOIN agg a USING (session_id);
        """
    ).fetch_df()
    con.close()
    return df


def extract_prior_user_product_sets(split_name: str) -> tuple[dict[str, set[int]], dict[str, set[int]], dict[str, set[int]], dict[str, set[str]]]:
    """Extract per-session sets of products viewed/carted/purchased & categories visited in trailing 7d prior sessions."""
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='4GB'; SET threads=4;")

    rows = con.execute(
        f"""
        WITH samp AS (
            SELECT session_id, user_id, split_name, session_start_ts
            FROM read_parquet('{SAMPLED_SESS}')
            WHERE split_name = '{split_name}'
        )
        SELECT
            s.session_id,
            e.product_id,
            e.event_type,
            e.category_l1
        FROM samp s
        JOIN read_parquet('{EV_GLOB}') e
          ON s.user_id = e.user_id
         AND e.ts < s.session_start_ts
         AND e.ts >= s.session_start_ts - INTERVAL '7 days';
        """
    ).fetchall()
    con.close()

    prior_prods: dict[str, set[int]] = {}
    prior_cart_prods: dict[str, set[int]] = {}
    prior_purch_prods: dict[str, set[int]] = {}
    prior_cats: dict[str, set[str]] = {}
    for sid, pid, et, cl1 in rows:
        sid_s = str(sid)
        pid_i = int(pid)
        prior_prods.setdefault(sid_s, set()).add(pid_i)
        if et == "cart":
            prior_cart_prods.setdefault(sid_s, set()).add(pid_i)
        elif et == "purchase":
            prior_purch_prods.setdefault(sid_s, set()).add(pid_i)
        if cl1:
            prior_cats.setdefault(sid_s, set()).add(str(cl1))
    return prior_prods, prior_cart_prods, prior_purch_prods, prior_cats


def _extract_prefix_v3_extensions(
    split_name: str,
    pdf: pd.DataFrame,
    v2_df: pd.DataFrame,
    prior_prods: dict[str, set[int]],
    prior_cart_prods: dict[str, set[int]],
    prior_purch_prods: dict[str, set[int]],
    prior_cats: dict[str, set[str]],
) -> pd.DataFrame:
    """Compute advanced causal prefix signals including cart hesitation and cross-session item revisits."""
    # Map session_id -> ordered pre-purchase product_ids and category_l1 arrays from sampled_pre_purchase_events
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='4GB'; SET threads=4;")
    ev_rows = con.execute(
        f"""
        SELECT e.session_id, e.product_id, e.category_l1
        FROM read_parquet('{SAMPLED_EV}') e
        JOIN (SELECT DISTINCT session_id FROM read_parquet('{SAMPLED_SESS}') WHERE split_name = '{split_name}') s
          USING (session_id)
        ORDER BY e.session_id, e.event_pos;
        """
    ).fetchall()
    con.close()

    sess_prods_map: dict[str, list[int]] = {}
    sess_cats_map: dict[str, list[str]] = {}
    for sid, pid, cl1 in ev_rows:
        s = str(sid)
        sess_prods_map.setdefault(s, []).append(int(pid))
        sess_cats_map.setdefault(s, []).append(str(cl1 or "unknown"))

    n = len(pdf)
    out = {c: np.zeros(n, dtype=np.float32) for c in PREFIX_V3_EXT_COLS}

    sids = pdf["session_id"].astype(str).tolist()
    k_arr = pdf["prefix_len"].to_numpy(dtype=np.int32)
    ev_col = pdf["seq_event_ids"].tolist()
    br_col = pdf["seq_brand_ids"].tolist()
    pr_col = pdf["seq_prices"].tolist()
    zp_col = pdf["seq_is_zero_price"].tolist()
    dt_col = pdf["seq_inter_event_sec"].tolist()
    pf_col = pdf["seq_prod_cum_freq"].tolist()

    mean_p = v2_df["mean_nonzero_price"].to_numpy(dtype=np.float64)
    std_p = v2_df["std_nonzero_price"].to_numpy(dtype=np.float64)
    last_p = v2_df["last_price"].to_numpy(dtype=np.float64)
    c_mean_p = v2_df["cart_mean_price"].to_numpy(dtype=np.float64)
    dur_sec = v2_df["prefix_duration_sec"].to_numpy(dtype=np.float64)
    n_carts = v2_df["n_carts"].to_numpy(dtype=np.float64)
    dom_c1 = v2_df["dom_cat_l1_id"].to_numpy(dtype=np.float64)
    last_c1 = v2_df["last_cat_l1_id"].to_numpy(dtype=np.float64)

    out["cart_rate_per_min"] = (n_carts / (dur_sec / 60.0 + 1.0)).astype(np.float32)
    out["last_price_zscore_in_prefix"] = ((last_p - mean_p) / (std_p + 1.0)).astype(np.float32)
    out["cart_vs_last_price_ratio"] = np.where(n_carts > 0, c_mean_p / (last_p + 1.0), 1.0).astype(np.float32)
    out["last_cat_match_dom"] = (last_c1 == dom_c1).astype(np.float32)

    for i in range(n):
        sid = sids[i]
        k = int(k_arr[i])
        ev = np.asarray(ev_col[i], dtype=np.int32)
        br = np.asarray(br_col[i], dtype=np.int32)
        pr = np.asarray(pr_col[i], dtype=np.float64)
        zp = np.asarray(zp_col[i], dtype=np.int32)
        dt = np.asarray(dt_col[i], dtype=np.float64)
        pf = np.asarray(pf_col[i], dtype=np.int32)

        # Cart hesitation & position signals
        c_idx = np.flatnonzero(ev == 2)
        if len(c_idx) > 0:
            first_c = int(c_idx[0])
            last_c = int(c_idx[-1])
            out["views_before_first_cart"][i] = float((ev[:first_c] == 1).sum())
            out["views_after_last_cart"][i] = float((ev[last_c + 1:] == 1).sum())
            out["last_ev_view_after_cart"][i] = 1.0 if ev[-1] == 1 else 0.0
        else:
            out["views_before_first_cart"][i] = float((ev == 1).sum())

        # Ultra-short 10s decay impulse
        rev_cum = np.zeros(len(ev), dtype=np.float64)
        if len(ev) > 1:
            rev_cum[:-1] = np.cumsum(np.maximum(0.0, dt[1:])[::-1])[::-1]
        if (ev == 2).any():
            out["cart_decay_10s"][i] = float(np.exp(-rev_cum[ev == 2] / 10.0).sum())
        if (ev == 1).any():
            out["view_decay_10s"][i] = float(np.exp(-rev_cum[ev == 1] / 10.0).sum())

        # Price step jumps
        nz_p = pr[(zp == 0) & (pr > 0.0)]
        if len(nz_p) >= 2:
            out["price_step_abs_mean"][i] = float(np.abs(np.diff(nz_p)).mean())

        # Inter-event dt quartiles
        if len(dt) >= 2:
            dts = np.maximum(0.0, dt[1:])
            p25, p75 = np.percentile(dts, [25.0, 75.0])
            out["dt_p25"][i] = float(p25)
            out["dt_p75"][i] = float(p75)
            out["dt_iqr"][i] = float(p75 - p25)
            out["min_inter_event_sec"][i] = float(dts.min())

        # Brand transitions & dominant brand match
        if len(ev) >= 2:
            same_b = br[1:] == br[:-1]
            out["same_brand_v_to_c"][i] = float(((ev[:-1] == 1) & (ev[1:] == 2) & same_b).sum())
            out["same_brand_v_to_v"][i] = float(((ev[:-1] == 1) & (ev[1:] == 1) & same_b).sum())
        uniq_b, cnt_b = np.unique(br, return_counts=True)
        dom_b = uniq_b[int(np.argmax(cnt_b))]
        out["last_brand_match_dom"][i] = 1.0 if br[-1] == dom_b else 0.0

        # Product revisit depth
        if len(pf) >= 2:
            s_pf = np.sort(pf)
            out["second_max_prod_freq"][i] = float(s_pf[-2])
        # Fraction of distinct prefix items visited >1 time
        # Since pf is cumulative frequency, pf == 2 counts each item once on its 2nd visit
        n_revisited_items = int((pf == 2).sum())
        n_uniq_items = max(1, int((pf == 1).sum()))
        out["prod_revisit_concentration"][i] = float(n_revisited_items / n_uniq_items)

        # Causal cross-session product & category overlap strictly over [0:k]
        prefix_pids = sess_prods_map.get(sid, [])[:k]
        prefix_cats = sess_cats_map.get(sid, [])[:k]
        if prefix_pids:
            pp_all = prior_prods.get(sid)
            if pp_all:
                out["u_prior_revisited_prod_cnt"][i] = float(sum(1 for p in prefix_pids if p in pp_all))
            pp_cart = prior_cart_prods.get(sid)
            if pp_cart:
                out["u_prior_carted_prod_match_cnt"][i] = float(sum(1 for p in prefix_pids if p in pp_cart))
            pp_purch = prior_purch_prods.get(sid)
            if pp_purch:
                out["u_prior_purchased_prod_match_cnt"][i] = float(sum(1 for p in prefix_pids if p in pp_purch))
        if prefix_cats:
            pc_all = prior_cats.get(sid)
            if pc_all:
                out["u_prior_cat_match_cnt"][i] = float(sum(1 for c in prefix_cats if c in pc_all))

    return pd.DataFrame(out)


def build_v3_split(split_name: str, v2_filename: str) -> pd.DataFrame:
    """Assemble v2 features + causal prior session history + v3 prefix extensions."""
    t0 = time.perf_counter()
    pdf = pd.read_parquet(
        SEQ_DIR / f"{split_name}_prefixes.parquet",
        columns=[
            "session_id", "user_id", "target", "completion_ratio", "prefix_len",
            "seq_event_ids", "seq_brand_ids", "seq_prices", "seq_is_zero_price",
            "seq_inter_event_sec", "seq_prod_cum_freq",
        ],
    )
    v2_df = pd.read_parquet(V2_DIR / v2_filename)
    assert len(pdf) == len(v2_df)

    hist_df = extract_causal_session_history_table(split_name)
    hist_aligned = pd.DataFrame({"session_id": pdf["session_id"].astype(str)}).merge(hist_df, on="session_id", how="left")
    hist_aligned = hist_aligned.drop(columns=["session_id"])

    p_prods, p_carts, p_purchs, p_cats = extract_prior_user_product_sets(split_name)
    ext_df = _extract_prefix_v3_extensions(split_name, pdf, v2_df, p_prods, p_carts, p_purchs, p_cats)

    merged = pd.concat([v2_df.reset_index(drop=True), hist_aligned.reset_index(drop=True), ext_df.reset_index(drop=True)], axis=1)
    assert int(merged.isna().sum().sum()) == 0
    print(f"  Built v3 raw features for {split_name} ({len(merged)} rows x {merged.shape[1]} cols) in {time.perf_counter()-t0:.1f}s", flush=True)
    return merged


def run_phase10_2_feature_discovery() -> dict[str, Any]:
    t0 = time.perf_counter()
    V3_DIR.mkdir(parents=True, exist_ok=True)
    P10_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    P10_DIR.mkdir(parents=True, exist_ok=True)

    print("=== PHASE 10.2: ADVANCED CAUSAL FEATURE DISCOVERY (TRAIN + VAL ONLY) ===", flush=True)
    schema_v2 = json.loads((OPT_CKPT_DIR / "feature_schema_v2.json").read_text(encoding="utf-8"))
    v2_selected = schema_v2["selected_feature_cols"]  # 89 non-redundant v2 features

    tr_v3 = build_v3_split("train", "train_features_v2.parquet")
    va_v3 = build_v3_split("val", "val_features_v2.parquet")

    v3_new_cols = [*USER_HISTORY_COLS, *PREFIX_V3_EXT_COLS]
    v3_all_cols = [*v2_selected, *v3_new_cols]
    assert "completion_ratio" not in v3_all_cols

    # Prune near-duplicate new columns (|r| >= 0.95 computed strictly on train)
    X_tr_raw = tr_v3[v3_all_cols].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(42)
    sub_i = rng.choice(len(tr_v3), size=min(80000, len(tr_v3)), replace=False)
    corr = np.abs(np.corrcoef(X_tr_raw[sub_i], rowvar=False))
    np.fill_diagonal(corr, 0.0)
    drop_red = set()
    for i in range(len(v2_selected), len(v3_all_cols)):
        for j in range(i):
            if not np.isnan(corr[i, j]) and float(corr[i, j]) >= 0.95:
                drop_red.add(v3_all_cols[i])
                break
    v3_pruned_cols = [c for c in v3_all_cols if c not in drop_red]

    # Save raw & train-fitted scaled matrices
    tr_v3.to_parquet(V3_DIR / "train_features_v3.parquet", index=False)
    va_v3.to_parquet(V3_DIR / "val_features_v3.parquet", index=False)

    scaler_v3 = RobustScaler()
    X_tr_s = np.clip(scaler_v3.fit_transform(tr_v3[v3_pruned_cols].to_numpy(dtype=np.float32)), -20.0, 20.0).astype(np.float32)
    X_va_s = np.clip(scaler_v3.transform(va_v3[v3_pruned_cols].to_numpy(dtype=np.float32)), -20.0, 20.0).astype(np.float32)
    joblib.dump(scaler_v3, P10_CKPT_DIR / "tabular_scaler_v3.joblib")

    for sname, arr_s, src_df in [("train", X_tr_s, tr_v3), ("val", X_va_s, va_v3)]:
        sdf = pd.DataFrame(arr_s, columns=v3_pruned_cols)
        sdf["target"] = src_df["target"].to_numpy(dtype=np.int64)
        sdf["completion_ratio"] = src_df["completion_ratio"].to_numpy(dtype=np.float64)
        sdf.to_parquet(V3_DIR / f"{sname}_features_v3_scaled.parquet", index=False)

    # Controlled feature ablations on LightGBM (TRAIN -> VAL ONLY)
    y_tr = tr_v3["target"].to_numpy(dtype=int)
    y_va = va_v3["target"].to_numpy(dtype=int)

    def _eval_lgb(cols: list[str], label: str) -> tuple[dict[str, Any], lgb.LGBMClassifier]:
        def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
            return ("pr_auc", float(average_precision_score(yt, yp)), True)

        clf = lgb.LGBMClassifier(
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
        t_f = time.perf_counter()
        clf.fit(
            tr_v3[cols].to_numpy(dtype=np.float32), y_tr,
            eval_set=[(va_v3[cols].to_numpy(dtype=np.float32), y_va)],
            eval_metric=_pr,
            callbacks=[lgb.early_stopping(45, first_metric_only=True, verbose=False)],
        )
        pv = clf.predict_proba(va_v3[cols].to_numpy(dtype=np.float32))[:, 1]
        pr_v = float(average_precision_score(y_va, pv))
        roc_v = float(roc_auc_score(y_va, pv))
        acc05 = float(((pv >= 0.5).astype(int) == y_va).mean())
        print(f"  [{label:30s}] feats={len(cols):3d} | val PR={pr_v:.5f} | ROC={roc_v:.5f} | Acc@0.5={acc05*100:.3f}% | {time.perf_counter()-t_f:.1f}s", flush=True)
        return {
            "label": label,
            "n_features": len(cols),
            "val_pr_auc": round(pr_v, 6),
            "val_roc_auc": round(roc_v, 6),
            "val_acc_th05": round(acc05, 6),
            "best_iter": int(clf.best_iteration_ or 0),
        }, clf

    v3_within_only = [*v2_selected, *[c for c in PREFIX_V3_EXT_COLS if not c.startswith("u_prior_") and c not in drop_red]]
    ablation = []
    r0, _ = _eval_lgb(v2_selected, "V2_baseline_89")
    r1, _ = _eval_lgb(v3_within_only, "V3_within_prefix_ext")
    r2, clf_full = _eval_lgb(v3_pruned_cols, "V3_with_prior_user_history")
    ablation.extend([r0, r1, r2])

    gains = clf_full.booster_.feature_importance(importance_type="gain")
    gain_df = pd.DataFrame({"feature": v3_pruned_cols, "lgb_gain": gains}).sort_values("lgb_gain", ascending=False)

    schema_v3 = {
        "v3_all_cols": v3_all_cols,
        "v3_pruned_cols": v3_pruned_cols,
        "dropped_collinear": sorted(drop_red),
        "ablation": ablation,
        "top30_by_gain": gain_df.head(30).to_dict(orient="records"),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (P10_CKPT_DIR / "feature_schema_v3.json").write_text(json.dumps(schema_v3, indent=2), encoding="utf-8")

    lines = [
        "# Phase 10.2: Advanced Causal Feature Discovery Report",
        "",
        f"**Runtime:** {schema_v3['runtime_seconds']}s | **Splits:** Strictly `train` + `val`",
        f"**Features Evaluated:** `89` (`V2`) + `16` causal trailing prior-session user features (`<=7d`) + `23` within-prefix hesitation/concentration/cross-session match features (pruned `{len(drop_red)}` collinear -> **`{len(v3_pruned_cols)}` features**).",
        "",
        "## 1. Controlled Feature Ablation (`LightGBM`, `train -> val`)",
        "",
        "| Feature Set | # Features | Val PR-AUC | Val ROC-AUC | Val Acc@0.5 | Best Iter |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in ablation:
        lines.append(f"| `{r['label']}` | {r['n_features']} | {r['val_pr_auc']:.5f} | {r['val_roc_auc']:.5f} | {r['val_acc_th05']*100:.3f}% | {r['best_iter']} |")
    lines += [
        "",
        "## 2. Top 25 Features by LightGBM Split Gain (`V3_with_prior_user_history`)",
        "",
        "| Rank | Feature | LightGBM Gain |",
        "|---:|---|---:|",
    ]
    for idx, row in enumerate(gain_df.head(25).itertuples(index=False), start=1):
        lines.append(f"| {idx} | `{row.feature}` | {row.lgb_gain:.1f} |")
    (P10_DIR / "advanced_feature_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return schema_v3


if __name__ == "__main__":
    run_phase10_2_feature_discovery()
