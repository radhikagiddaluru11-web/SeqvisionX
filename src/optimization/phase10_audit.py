"""Phase 10.1: Full Project, Prior User-History Availability, and Bayes Accuracy Ceiling Audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
P10_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"
SESS_GLOB = (PROJECT_ROOT / "datasets" / "processed" / "reconstructed_sessions" / "shard=*" / "sessions.parquet").as_posix()
SAMPLED_SESS = (PROJECT_ROOT / "datasets" / "processed" / "sequences" / "sampled_sessions.parquet").as_posix()


def run_phase10_1_audit() -> dict[str, Any]:
    P10_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify original, Phase 8 optimization checkpoints, and evaluation reports exist
    ckpt_status = {
        "original_baselines": sorted([p.name for p in (PROJECT_ROOT / "checkpoints" / "baselines").glob("*")]),
        "original_proposed": sorted([p.name for p in (PROJECT_ROOT / "checkpoints" / "proposed").glob("*")]),
        "phase8_optimized": sorted([p.name for p in (PROJECT_ROOT / "checkpoints" / "optimization").glob("*")]),
    }

    # 2. Check trailing 7-day causal prior user-session availability via DuckDB out-of-core
    con = duckdb.connect(database=":memory:")
    con.execute("SET memory_limit='4GB'; SET threads=4;")

    hist_stats = con.execute(
        f"""
        WITH samp AS (
            SELECT session_id, user_id, split_name, session_start_ts, target
            FROM read_parquet('{SAMPLED_SESS}')
        ),
        hist AS (
            SELECT
                s.session_id,
                s.split_name,
                s.target,
                COUNT(p.session_id) AS n_prior_7d_sessions,
                COALESCE(SUM(CASE WHEN p.is_purchase_session THEN 1 ELSE 0 END), 0) AS n_prior_7d_purchases,
                COALESCE(SUM(p.n_carts), 0) AS n_prior_7d_carts
            FROM samp s
            LEFT JOIN read_parquet('{SESS_GLOB}') p
              ON s.user_id = p.user_id
             AND p.split_name = s.split_name
             AND p.session_end_ts < s.session_start_ts
             AND p.session_end_ts >= s.session_start_ts - INTERVAL '7 days'
            GROUP BY s.session_id, s.split_name, s.target
        )
        SELECT
            split_name,
            COUNT(*) AS n_sessions,
            SUM(CASE WHEN n_prior_7d_sessions > 0 THEN 1 ELSE 0 END) AS with_prior_7d_sess,
            AVG(CASE WHEN target = 1 THEN (n_prior_7d_sessions > 0)::INT ELSE NULL END) AS frac_pos_with_prior,
            AVG(CASE WHEN target = 0 THEN (n_prior_7d_sessions > 0)::INT ELSE NULL END) AS frac_neg_with_prior,
            AVG(CASE WHEN n_prior_7d_purchases > 0 THEN target ELSE NULL END) AS pos_rate_if_prior_purch,
            AVG(CASE WHEN n_prior_7d_carts > 0 THEN target ELSE NULL END) AS pos_rate_if_prior_cart
        FROM hist
        GROUP BY split_name
        ORDER BY split_name;
        """
    ).fetchall()
    con.close()

    prior_history_summary = [
        {
            "split": r[0],
            "n_sessions": int(r[1]),
            "with_prior_7d_sessions": int(r[2]),
            "pct_with_prior_7d": round(100.0 * float(r[2]) / max(1, int(r[1])), 2),
            "pos_with_prior_pct": round(100.0 * float(r[3] or 0.0), 2),
            "neg_with_prior_pct": round(100.0 * float(r[4] or 0.0), 2),
            "pos_rate_if_prior_purch": round(float(r[5] or 0.0), 4),
            "pos_rate_if_prior_cart": round(float(r[6] or 0.0), 4),
        }
        for r in hist_stats
    ]

    # 3. Inspect Val Prefix Separability & Bayes Accuracy Bound
    va_df = pd.read_parquet(
        PROJECT_ROOT / "datasets" / "processed" / "features_v2" / "val_features_v2.parquet",
        columns=["target", "completion_ratio", "n_events_prefix", "n_carts", "has_cart_flag", "n_unique_products", "last_event_is_cart"],
    )
    y_va = va_df["target"].to_numpy(dtype=int)
    no_cart = va_df["has_cart_flag"] == 0
    has_cart = va_df["has_cart_flag"] == 1

    # Empirical coarse-state Bayes accuracy upper bound using exact (n_events, has_cart, last_cart) bins on val
    grp = va_df.groupby(["n_events_prefix", "n_carts", "last_event_is_cart", "n_unique_products"])["target"].agg(["count", "sum"])
    irreducible_err = float(np.minimum(grp["sum"], grp["count"] - grp["sum"]).sum()) / len(va_df)
    coarse_bayes_acc = 1.0 - irreducible_err

    # Also compute theoretical recall/precision curve required to hit 94% on test_clean (pos=10.5075%)
    p_test = 0.105075
    maj_test = 1.0 - p_test
    needed_diff = 0.94 - maj_test  # (TP - FP)/N >= 0.045075
    min_recall_at_100_prec = needed_diff / p_test
    min_recall_at_70_prec = needed_diff / (p_test * (1.0 - (0.30 / 0.70)))

    val_separability = {
        "val_n_rows": int(len(va_df)),
        "val_pos_rate": round(float(y_va.mean()), 6),
        "val_no_cart_rows": int(no_cart.sum()),
        "val_no_cart_pct_of_all": round(100.0 * float(no_cart.mean()), 2),
        "val_no_cart_pos_rate": round(float(va_df.loc[no_cart, "target"].mean()), 4),
        "val_pct_of_all_positives_without_cart": round(100.0 * float(va_df.loc[no_cart, "target"].sum()) / max(1, int(y_va.sum())), 2),
        "val_has_cart_rows": int(has_cart.sum()),
        "val_has_cart_pos_rate": round(float(va_df.loc[has_cart, "target"].mean()), 4),
        "val_coarse_state_bayes_acc_bound": round(coarse_bayes_acc, 6),
        "math_min_recall_for_94pct_at_100pct_prec": round(min_recall_at_100_prec, 4),
        "math_min_recall_for_94pct_at_70pct_prec": round(min_recall_at_70_prec, 4),
    }

    report = {
        "checkpoints": ckpt_status,
        "prior_7d_user_history_by_split": prior_history_summary,
        "val_separability_and_bayes_math": val_separability,
    }
    (P10_DIR / "phase10_1_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== PHASE 10.1 FULL AUDIT ===", flush=True)
    print("Trailing 7-day Causal Prior User History Availability:")
    for h in prior_history_summary:
        print(
            f"  {h['split']:12s} | sessions={h['n_sessions']:6d} | with_prior_7d={h['pct_with_prior_7d']:5.2f}% "
            f"(pos={h['pos_with_prior_pct']:5.2f}% vs neg={h['neg_with_prior_pct']:5.2f}%) | "
            f"P(buy|prior_purch)={h['pos_rate_if_prior_purch']:.4f} | P(buy|prior_cart)={h['pos_rate_if_prior_cart']:.4f}"
        )
    print("\nValidation Separability & 94% Target Math:")
    for k, v in val_separability.items():
        print(f"  {k}: {v}")
    return report


if __name__ == "__main__":
    run_phase10_1_audit()
