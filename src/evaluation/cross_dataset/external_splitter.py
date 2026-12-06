"""Phase 13 Step 8: Customer-Disjoint Chronological Splitter & Leakage Audit for Retailrocket."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROC_RR_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def create_external_splits_and_audit(
    proc_dir: Path | str = PROC_RR_DIR,
    out_dir: Path | str = CROSS_OUT_DIR,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> dict[str, Any]:
    """Split eligible sessions strictly by visitorid ordered chronologically by visitor start time."""
    pdir = Path(proc_dir)
    elig_sess = pd.read_parquet(pdir / "eligible_sessions.parquet")
    elig_ev = pd.read_parquet(pdir / "eligible_pre_events.parquet")
    all_sess = pd.read_parquet(pdir / "all_sessions.parquet")

    # Sort unique eligible visitors by earliest eligible session start timestamp (chronological visitor assignment)
    vis_order = (
        elig_sess.groupby("user_id")["session_start_ts"]
        .min()
        .sort_values(kind="mergesort")
        .index.to_numpy()
    )
    n_vis = len(vis_order)
    c1 = int(round(n_vis * train_frac))
    c2 = int(round(n_vis * (train_frac + val_frac)))

    train_users = set(vis_order[:c1].tolist())
    val_users = set(vis_order[c1:c2].tolist())
    test_users = set(vis_order[c2:].tolist())

    def _assign_split(uid: int) -> str:
        if uid in train_users:
            return "train"
        if uid in val_users:
            return "val"
        return "test"

    elig_sess["split_name"] = elig_sess["user_id"].map(_assign_split)
    elig_ev["split_name"] = elig_ev["user_id"].map(_assign_split)
    all_sess["split_name"] = all_sess["user_id"].map(
        lambda u: "train" if u in train_users else ("val" if u in val_users else ("test" if u in test_users else "other"))
    )

    elig_sess.to_parquet(pdir / "eligible_sessions.parquet", index=False)
    elig_ev.to_parquet(pdir / "eligible_pre_events.parquet", index=False)
    all_sess.to_parquet(pdir / "all_sessions.parquet", index=False)

    # Strict Leakage Verification Checks
    tr_u = set(elig_sess.loc[elig_sess["split_name"] == "train", "user_id"].unique())
    va_u = set(elig_sess.loc[elig_sess["split_name"] == "val", "user_id"].unique())
    te_u = set(elig_sess.loc[elig_sess["split_name"] == "test", "user_id"].unique())

    tr_s = set(elig_sess.loc[elig_sess["split_name"] == "train", "session_id"].unique())
    va_s = set(elig_sess.loc[elig_sess["split_name"] == "val", "session_id"].unique())
    te_s = set(elig_sess.loc[elig_sess["split_name"] == "test", "session_id"].unique())

    user_overlap = len(tr_u & va_u) + len(tr_u & te_u) + len(va_u & te_u)
    sess_overlap = len(tr_s & va_s) + len(tr_s & te_s) + len(va_s & te_s)
    purch_tokens_in_pre = int((elig_ev["event_type"] == "purchase").sum())

    mean_ts = {
        sp: float(elig_sess.loc[elig_sess["split_name"] == sp, "session_start_ts"].mean())
        for sp in ("train", "val", "test")
    }
    chronological_ok = bool(mean_ts["train"] < mean_ts["val"] < mean_ts["test"])

    audit = {
        "split_method": "customer_disjoint_chronological_by_visitor_first_ts",
        "ratios": {"train": train_frac, "val": val_frac, "test": round(1.0 - train_frac - val_frac, 4)},
        "counts": {
            sp: {
                "sessions": int((elig_sess["split_name"] == sp).sum()),
                "visitors": int(elig_sess.loc[elig_sess["split_name"] == sp, "user_id"].nunique()),
                "positives": int(elig_sess.loc[elig_sess["split_name"] == sp, "is_purchase_session"].sum()),
                "positive_rate": round(float(elig_sess.loc[elig_sess["split_name"] == sp, "is_purchase_session"].mean()), 6),
                "mean_session_start_epoch_sec": round(mean_ts[sp], 1),
            }
            for sp in ("train", "val", "test")
        },
        "leakage_checks": {
            "customer_overlap_across_splits": int(user_overlap),
            "session_overlap_across_splits": int(sess_overlap),
            "purchase_events_inside_pre_purchase_inputs": purch_tokens_in_pre,
            "chronological_split_ordering": chronological_ok,
            "all_passed": bool(user_overlap == 0 and sess_overlap == 0 and purch_tokens_in_pre == 0 and chronological_ok),
        },
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "external_split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if not audit["leakage_checks"]["all_passed"]:
        raise RuntimeError(f"External split leakage audit FAILED: {audit['leakage_checks']}")
    return audit
