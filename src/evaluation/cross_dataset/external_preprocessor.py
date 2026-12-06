"""Phase 13 Step 13.4: Causal Prefix Extraction & Feature Matrix Builder for Retailrocket."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.evaluation.cross_dataset.feature_mapper import build_feature_mapping
from src.feature_engineering.behavioural_features import compute_behavioural_and_price_features
from src.feature_engineering.sequence_features import compute_sequence_features
from src.feature_engineering.temporal_features import compute_temporal_features


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROC_RR_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RATIOS = (0.20, 0.40, 0.60, 0.80)


def _smoothed_prior_map(keys: np.ndarray, targets: np.ndarray, global_mean: float, smoothing: float = 100.0) -> dict[int, float]:
    df = pd.DataFrame({"k": keys, "y": targets})
    grp = df.groupby("k", sort=False)["y"].agg(["sum", "count"])
    sm = (grp["sum"] + smoothing * global_mean) / (grp["count"] + smoothing)
    return {int(i): float(v) for i, v in sm.items()}


def _extract_user_history_for_split(proc_dir: Path, split_name: str) -> tuple[pd.DataFrame, dict[str, set[int]], dict[str, set[int]], dict[str, set[int]], dict[str, set[int]]]:
    """Causal prior 24h/72h/7d user session & product/cat history strictly BEFORE curr_sess.start_ts."""
    all_sess_p = str(proc_dir / "all_sessions.parquet").replace("\\", "/")
    elig_sess_p = str(proc_dir / "eligible_sessions.parquet").replace("\\", "/")
    all_ev_p = str(proc_dir / "all_clean_events.parquet").replace("\\", "/")

    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='4GB'; SET threads=4;")

    hist_df = con.execute(
        f"""
        WITH samp AS (
            SELECT session_id, user_id, session_start_ts
            FROM read_parquet('{elig_sess_p}')
            WHERE split_name = '{split_name}'
        ),
        prior_all AS (
            SELECT
                s.session_id AS cur_session_id,
                s.session_start_ts - p.session_end_ts AS gap_sec,
                p.n_events, p.n_views, p.n_carts, p.n_purchases, p.duration_sec, p.is_purchase_session,
                ROW_NUMBER() OVER (PARTITION BY s.session_id ORDER BY p.session_end_ts DESC) AS rn
            FROM samp s
            JOIN read_parquet('{all_sess_p}') p
              ON s.user_id = p.user_id
             AND p.session_end_ts < s.session_start_ts
             AND p.session_end_ts >= s.session_start_ts - 604800.0
        ),
        agg AS (
            SELECT
                cur_session_id AS session_id,
                SUM(CASE WHEN gap_sec <= 86400.0 THEN 1 ELSE 0 END) AS u_prior_24h_sessions,
                SUM(CASE WHEN gap_sec <= 259200.0 THEN 1 ELSE 0 END) AS u_prior_72h_sessions,
                COUNT(*) AS u_prior_7d_sessions,
                MIN(gap_sec) / 3600.0 AS u_hours_since_last_sess,
                SUM(n_views) AS u_prior_7d_views,
                SUM(n_carts) AS u_prior_7d_carts,
                SUM(n_purchases) AS u_prior_7d_purchases,
                SUM(CASE WHEN gap_sec <= 86400.0 THEN n_carts ELSE 0 END) AS u_prior_24h_carts,
                SUM(CASE WHEN gap_sec <= 86400.0 THEN n_purchases ELSE 0 END) AS u_prior_24h_purchases,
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
        LEFT JOIN agg a USING (session_id)
        """
    ).fetch_df()

    # Exact prior product/category sets strictly < cur session_start_ts within 30 days
    match_rows = con.execute(
        f"""
        WITH samp AS (
            SELECT session_id, user_id, session_start_ts FROM read_parquet('{elig_sess_p}') WHERE split_name = '{split_name}'
        )
        SELECT DISTINCT s.session_id, e.product_id, e.event_type, e.cat_l1_id
        FROM samp s
        JOIN read_parquet('{all_ev_p}') e
          ON s.user_id = e.user_id
         AND e.ts_sec < s.session_start_ts
         AND e.ts_sec >= s.session_start_ts - 2592000.0
        """
    ).fetchall()
    con.close()

    p_prods: dict[str, set[int]] = {}
    p_carts: dict[str, set[int]] = {}
    p_purchs: dict[str, set[int]] = {}
    p_cats: dict[str, set[int]] = {}
    for sid, pid, et, cl1 in match_rows:
        s = str(sid)
        pi = int(pid)
        p_prods.setdefault(s, set()).add(pi)
        if et == "cart":
            p_carts.setdefault(s, set()).add(pi)
        elif et == "purchase":
            p_purchs.setdefault(s, set()).add(pi)
        if cl1 and int(cl1) > 1:
            p_cats.setdefault(s, set()).add(int(cl1))

    return hist_df, p_prods, p_carts, p_purchs, p_cats


def build_retailrocket_prefix_datasets(
    proc_dir: Path | str = PROC_RR_DIR,
    max_seq_len: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate leakage-free prefixes (20/40/60/80%) and REES46-aligned causal feature matrices."""
    pdir = Path(proc_dir)
    fmap = build_feature_mapping(out_dir=None)
    common_cols: list[str] = fmap["common_behavioural_cols"]
    rr_extra_cols: list[str] = fmap["retailrocket_local_extra_cols"]
    rr_native_cols: list[str] = fmap["retailrocket_native_feature_cols"]

    elig_sess = pd.read_parquet(pdir / "eligible_sessions.parquet")
    elig_ev = pd.read_parquet(pdir / "eligible_pre_events.parquet")
    ev_by_sid = {sid: grp for sid, grp in elig_ev.groupby("session_id", sort=False)}

    split_dfs: dict[str, pd.DataFrame] = {}
    seq_dfs: dict[str, pd.DataFrame] = {}

    for sp in ("train", "val", "test"):
        sp_sess = elig_sess[elig_sess["split_name"] == sp].reset_index(drop=True)
        hist_df, p_prods, p_carts, p_purchs, p_cats = _extract_user_history_for_split(pdir, sp)
        hist_map = hist_df.set_index("session_id").to_dict("index")

        rows: list[dict[str, Any]] = []
        seq_rows: list[dict[str, Any]] = []

        for _, srow in sp_sess.iterrows():
            sid = str(srow["session_id"])
            uid = int(srow["user_id"])
            tgt = int(srow["is_purchase_session"])
            grp = ev_by_sid[sid]
            ev_all = grp["event_type"].to_numpy()
            pid_all = grp["product_id"].to_numpy(dtype=np.int64)
            c1_all = grp["cat_l1_id"].to_numpy(dtype=np.int32)
            c2_all = grp["cat_l2_id"].to_numpy(dtype=np.int32)
            ts_all = grp["ts_sec"].to_numpy(dtype=np.float64)
            L_full = len(ev_all)
            dt_all = np.zeros(L_full, dtype=np.float64)
            if L_full >= 2:
                dt_all[1:] = np.maximum(0.0, np.diff(ts_all))

            # Cumulative product frequencies across pre-purchase events
            pf_all = np.zeros(L_full, dtype=np.int32)
            seen_cnt: dict[int, int] = {}
            for i_e, pi in enumerate(pid_all):
                c_now = seen_cnt.get(int(pi), 0) + 1
                seen_cnt[int(pi)] = c_now
                pf_all[i_e] = c_now

            uh = hist_map.get(sid, {})
            zeros_dummy = np.zeros(L_full, dtype=np.float64)
            zflags_dummy = np.ones(L_full, dtype=np.int32)

            for ratio in RATIOS:
                k = max(1, min(L_full, int(round(ratio * L_full))))
                ev = ev_all[:k]
                pids = pid_all[:k]
                c1 = c1_all[:k]
                c2 = c2_all[:k]
                ts = ts_all[:k]
                dts = dt_all[:k]
                pf = pf_all[:k]

                bf = compute_behavioural_and_price_features(
                    ev, pids, c2, np.ones(k, dtype=np.int32), zeros_dummy[:k], zflags_dummy[:k], (c1 > 1), zflags_dummy[:k]
                )
                tf = compute_temporal_features(ts, dts, ev)
                sf = compute_sequence_features(ev, pids, c2, ts)

                # Additional causal v2 & v3 domain-equivalent features
                d_row: dict[str, Any] = {**bf, **tf, **sf, **{k_h: float(uh.get(k_h, 0.0)) for k_h in [
                    "u_prior_24h_sessions", "u_prior_72h_sessions", "u_prior_7d_sessions", "u_hours_since_last_sess",
                    "u_prior_7d_views", "u_prior_7d_carts", "u_prior_7d_purchases", "u_prior_24h_carts",
                    "u_prior_24h_purchases", "u_prior_7d_purch_rate", "u_prior_7d_cart_to_view",
                    "u_last_sess_had_cart", "u_last_sess_had_purch", "u_last_sess_n_events",
                    "u_last_sess_duration_sec", "u_mean_prior_sess_events",
                ]}}

                # Fill exact v2 & v3 derived formulas matching phase2_features.py & phase10_features.py
                d_row["max_prod_cum_freq"] = float(pf.max())
                d_row["mean_prod_cum_freq"] = float(pf.mean())
                d_row["tail3_max_prod_freq"] = float(pf[-min(3, k):].max())

                c_idx = np.flatnonzero(ev == "cart")
                if len(c_idx) > 0:
                    c_pf = pf[c_idx]
                    d_row["cart_prod_cum_freq_max"] = float(c_pf.max())
                    d_row["first_cart_rel_pos"] = float((c_idx[0] + 1) / k)
                    d_row["last_cart_rel_pos"] = float((c_idx[-1] + 1) / k)
                    d_row["cart_span_ratio"] = float((c_idx[-1] - c_idx[0]) / max(1, k - 1))
                    d_row["views_before_first_cart"] = float((ev[: int(c_idx[0])] == "view").sum())
                    d_row["views_after_last_cart"] = float((ev[int(c_idx[-1]) + 1 :] == "view").sum())
                    d_row["last_ev_view_after_cart"] = 1.0 if ev[-1] == "view" else 0.0
                else:
                    d_row["cart_prod_cum_freq_max"] = 0.0
                    d_row["first_cart_rel_pos"] = 1.5
                    d_row["last_cart_rel_pos"] = -0.5
                    d_row["cart_span_ratio"] = 0.0
                    d_row["views_before_first_cart"] = float((ev == "view").sum())
                    d_row["views_after_last_cart"] = 0.0
                    d_row["last_ev_view_after_cart"] = 0.0

                d_row["is_last_cart_on_repeat_prod"] = 1.0 if (ev[-1] == "cart" and pf[-1] >= 2) else 0.0
                t3 = ev[-min(3, k):]
                d_row["tail3_cart_ratio"] = float((t3 == "cart").sum()) / float(len(t3))
                d_row["tail5_cart_count"] = float((ev[-min(5, k):] == "cart").sum())
                d_row["cart_rate_per_min"] = float((ev == "cart").sum() / (d_row["prefix_duration_sec"] / 60.0 + 1.0))

                d_row["cart_to_view_decay_60s"] = float(d_row["cart_decay_60s"] / (d_row["view_decay_60s"] + 0.05))
                d_row["cart_to_view_decay_300s"] = float(d_row["cart_decay_300s"] / (d_row["view_decay_300s"] + 0.05))
                d_row["last_to_mean_dt_ratio"] = float((d_row["last_inter_event_sec"] + 1.0) / (d_row["mean_inter_event_sec"] + 1.0))
                d_row["dt_cv"] = float(d_row["std_inter_event_sec"] / (d_row["mean_inter_event_sec"] + 1.0))

                # Decays
                rev_cum = np.zeros(k, dtype=np.float64)
                if k >= 2:
                    dts_pos = np.maximum(0.0, dts[1:])
                    rev_cum[:-1] = np.cumsum(dts_pos[::-1])[::-1]
                vm, cm = (ev == "view"), (ev == "cart")
                d_row["view_decay_1800s"] = float(np.exp(-rev_cum[vm] / 1800.0).sum()) if vm.any() else 0.0
                d_row["view_decay_10s"] = float(np.exp(-rev_cum[vm] / 10.0).sum()) if vm.any() else 0.0
                d_row["cart_decay_10s"] = float(np.exp(-rev_cum[cm] / 10.0).sum()) if cm.any() else 0.0

                if k >= 2:
                    dts_nz = np.maximum(0.0, dts[1:])
                    d_row["last3_mean_dt"] = float(dts_nz[-min(3, len(dts_nz)):].mean())
                    d_row["zero_dt_ratio"] = float((dts_nz <= 1.0).mean())
                    p25, p75 = np.percentile(dts_nz, [25.0, 75.0])
                    d_row["dt_iqr"] = float(p75 - p25)
                    d_row["min_inter_event_sec"] = float(dts_nz.min())
                    denom = float(k - 1)
                    d_row["cat1_switch_count"] = float((c1[1:] != c1[:-1]).sum())
                    d_row["cat1_switch_rate"] = float(d_row["cat1_switch_count"] / denom)
                    d_row["cat2_switch_rate"] = float((c2[1:] != c2[:-1]).sum() / denom)
                else:
                    d_row["last3_mean_dt"] = d_row["zero_dt_ratio"] = d_row["dt_iqr"] = d_row["min_inter_event_sec"] = 0.0
                    d_row["cat1_switch_count"] = d_row["cat1_switch_rate"] = d_row["cat2_switch_rate"] = 0.0

                # Calendar DOW (epoch 0 = 1970-01-01 = Thursday = 3)
                dow = float((int(float(ts[-1]) // 86400.0) + 3) % 7)
                d_row["day_of_week_sin"] = float(math.sin(2.0 * math.pi * dow / 7.0))
                d_row["day_of_week_cos"] = float(math.cos(2.0 * math.pi * dow / 7.0))
                d_row["is_weekend"] = 1.0 if dow >= 5 else 0.0

                # Category structural + local IDs
                u_c1, cnt_c1 = np.unique(c1, return_counts=True)
                dom_c1 = int(u_c1[int(np.argmax(cnt_c1))])
                d_row["cat1_hhi"] = float(np.sum((cnt_c1 / float(k)) ** 2))
                d_row["dom_cat_l1_id"] = float(dom_c1)
                d_row["last_cat_l1_id"] = float(c1[-1])
                d_row["last_cat_l2_id"] = float(c2[-1])
                d_row["last_cat_is_unknown"] = 1.0 if int(c1[-1]) <= 1 else 0.0
                d_row["last_cat_match_dom"] = 1.0 if int(c1[-1]) == dom_c1 else 0.0

                # Revisit depth & concentration
                d_row["second_max_prod_freq"] = float(np.sort(pf)[-2]) if k >= 2 else 0.0
                d_row["prod_revisit_concentration"] = float(int((pf == 2).sum()) / max(1, int((pf == 1).sum())))

                # Causal cross-session overlap strictly [0:k]
                pp_all = p_prods.get(sid)
                pp_c = p_carts.get(sid)
                pp_p = p_purchs.get(sid)
                pc_all = p_cats.get(sid)
                d_row["u_prior_revisited_prod_cnt"] = float(sum(1 for p in pids if pp_all and int(p) in pp_all))
                d_row["u_prior_carted_prod_match_cnt"] = float(sum(1 for p in pids if pp_c and int(p) in pp_c))
                d_row["u_prior_purchased_prod_match_cnt"] = float(sum(1 for p in pids if pp_p and int(p) in pp_p))
                d_row["u_prior_cat_match_cnt"] = float(sum(1 for c in c1 if pc_all and int(c) in pc_all))

                # Ensure every metadata field + target attached cleanly
                d_row["session_id"] = sid
                d_row["user_id"] = uid
                d_row["target"] = tgt
                d_row["completion_ratio"] = float(ratio)
                d_row["prefix_len"] = int(k)
                rows.append(d_row)

                # Compact sequence arrays strictly 0..min(k, max_seq_len)-1 (for Retailrocket EASP-Net)
                k_tr = min(k, max_seq_len)
                ev_ids = [1 if e == "view" else 2 for e in ev[-k_tr:]]
                seq_rows.append({
                    "session_id": sid,
                    "user_id": uid,
                    "target": tgt,
                    "completion_ratio": float(ratio),
                    "prefix_len": int(k_tr),
                    "seq_event_ids": ev_ids,
                    "seq_cat_l1_ids": c1[-k_tr:].tolist(),
                    "seq_cat_l2_ids": c2[-k_tr:].tolist(),
                    "seq_inter_event_sec": dts[-k_tr:].tolist(),
                    "seq_prod_cum_freq": pf[-k_tr:].tolist(),
                })

        df_sp = pd.DataFrame(rows)
        split_dfs[sp] = df_sp
        seq_dfs[sp] = pd.DataFrame(seq_rows)
        print(f"  [external_preprocessor] built split={sp} ({len(df_sp):,} prefix rows)", flush=True)

    # Fit Bayesian smoothed category priors STRICTLY on Retailrocket train (5-fold user-OOF on train!)
    tr_df = split_dfs["train"]
    gmean = float(tr_df["target"].mean())
    y_tr = tr_df["target"].to_numpy(dtype=int)
    tr_u = tr_df["user_id"].to_numpy(dtype=np.int64)
    folds = (tr_u % 5).astype(int)

    prior_cols = ["prior_cat_l1_last", "prior_cat_l1_dom", "prior_cat_l2_last", "prior_event_combo_last"]

    def _combo_key(df_in: pd.DataFrame) -> np.ndarray:
        is_c = (df_in["views_after_last_cart"].to_numpy() == 0) & (df_in["cart_share"].to_numpy() > 0)
        return df_in["last_cat_l1_id"].to_numpy(dtype=np.int64) * 10 + is_c.astype(np.int64)

    for df_s in split_dfs.values():
        df_s["_combo"] = _combo_key(df_s)

    key_col_map = {
        "prior_cat_l1_last": "last_cat_l1_id",
        "prior_cat_l1_dom": "dom_cat_l1_id",
        "prior_cat_l2_last": "last_cat_l2_id",
        "prior_event_combo_last": "_combo",
    }

    for pc, kc in key_col_map.items():
        tr_keys = tr_df[kc].to_numpy(dtype=np.int64)
        oof_vals = np.full(len(tr_df), gmean, dtype=np.float32)
        for f in range(5):
            in_m = folds != f
            out_m = folds == f
            mp = _smoothed_prior_map(tr_keys[in_m], y_tr[in_m], gmean, smoothing=100.0)
            oof_vals[out_m] = [mp.get(int(k), gmean) for k in tr_keys[out_m]]
        tr_df[pc] = oof_vals

        full_map = _smoothed_prior_map(tr_keys, y_tr, gmean, smoothing=100.0)
        for sp in ("val", "test"):
            sp_df = split_dfs[sp]
            sp_k = sp_df[kc].to_numpy(dtype=np.int64)
            sp_df[pc] = np.array([full_map.get(int(k), gmean) for k in sp_k], dtype=np.float32)

    for df_s in split_dfs.values():
        df_s.drop(columns=["_combo"], inplace=True)

    # Fit RobustScaler strictly on Retailrocket train over rr_native_cols
    scaler_rr = RobustScaler()
    X_tr_rr = tr_df[rr_native_cols].to_numpy(dtype=np.float32)
    scaler_rr.fit(X_tr_rr)
    joblib.dump(scaler_rr, pdir / "rr_native_scaler.joblib")

    # Save unscaled + scaled + sequence Parquets
    schema_out = {
        "common_cols": common_cols,
        "rr_extra_cols": rr_extra_cols,
        "rr_native_cols": rr_native_cols,
        "n_common": len(common_cols),
        "n_rr_native": len(rr_native_cols),
    }
    (pdir / "rr_feature_schema.json").write_text(json.dumps(schema_out, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {"schema": schema_out, "splits": {}}
    meta_cols = ["session_id", "user_id", "target", "completion_ratio", "prefix_len"]
    for sp in ("train", "val", "test"):
        df_s = split_dfs[sp]
        assert int(df_s[rr_native_cols].isna().sum().sum()) == 0
        df_s[meta_cols + rr_native_cols].to_parquet(pdir / f"{sp}_rr_features.parquet", index=False)

        xs = np.clip(scaler_rr.transform(df_s[rr_native_cols].to_numpy(dtype=np.float32)), -20.0, 20.0).astype(np.float32)
        sdf = pd.DataFrame(xs, columns=rr_native_cols)
        for mc in meta_cols:
            sdf[mc] = df_s[mc].values
        sdf[meta_cols + rr_native_cols].to_parquet(pdir / f"{sp}_rr_features_scaled.parquet", index=False)
        seq_dfs[sp].to_parquet(pdir / f"{sp}_rr_prefixes.parquet", index=False)

        summary["splits"][sp] = {
            "n_prefixes": int(len(df_s)),
            "n_positives": int(df_s["target"].sum()),
            "positive_rate": round(float(df_s["target"].mean()), 6),
        }

    return summary
