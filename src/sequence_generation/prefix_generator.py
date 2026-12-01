"""Phase 4.2: Generate partial sequence prefixes at 20%, 40%, 60%, 80% completion
with strict pre-cutoff isolation, encoded sequence arrays, and target/horizon metadata.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

from src.sequence_generation.build_sequences import DEFAULT_SEQ_CFG, load_seq_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def compute_prefix_len(pre_purchase_len: int, ratio: float) -> int:
    """Floor rounding with minimum 1 observed event per checkpoint."""
    return max(1, int(math.floor(ratio * pre_purchase_len)))


def encode_prefix_slice(
    ev_types: np.ndarray,
    cat_l1: np.ndarray,
    cat_l2: np.ndarray,
    brands: np.ndarray,
    prices: np.ndarray,
    zero_flags: np.ndarray,
    inter_secs: np.ndarray,
    prod_ids: np.ndarray,
    ts_epochs: np.ndarray,
    k: int,
    max_seq_len: int,
    vocabs: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Encode strictly events [0:k] (truncated to last max_seq_len steps for tensor inputs)."""
    start = max(0, k - max_seq_len)
    sl_ev = ev_types[start:k]
    sl_c1 = cat_l1[start:k]
    sl_c2 = cat_l2[start:k]
    sl_br = brands[start:k]
    sl_pr = prices[start:k]
    sl_zf = zero_flags[start:k]
    sl_dt = inter_secs[start:k].copy()
    if len(sl_dt) > 0 and start == 0:
        sl_dt[0] = 0.0

    ev_map = vocabs["event_type"]
    c1_map = vocabs["category_l1"]
    c2_map = vocabs["category_l2"]
    br_map = vocabs["brand"]

    # Running product & category visit count up to step t within observed prefix [0:k]
    seen_prod: dict[int, int] = {}
    prod_freq_seq: list[int] = []
    for p in prod_ids[:k]:
        pid = int(p)
        seen_prod[pid] = seen_prod.get(pid, 0) + 1
        prod_freq_seq.append(seen_prod[pid])

    return {
        "seq_event_ids": [ev_map.get(str(x), 1) for x in sl_ev],
        "seq_cat_l1_ids": [c1_map.get(str(x), 1) for x in sl_c1],
        "seq_cat_l2_ids": [c2_map.get(str(x), 1) for x in sl_c2],
        "seq_brand_ids": [br_map.get(str(x), 1) for x in sl_br],
        "seq_prices": [float(x) for x in sl_pr],
        "seq_is_zero_price": [int(bool(x)) for x in sl_zf],
        "seq_inter_event_sec": [float(x) for x in sl_dt],
        "seq_prod_cum_freq": prod_freq_seq[start:k],
        "prediction_ts_epoch": float(ts_epochs[k - 1]),
    }


def generate_prefixes(seq_cfg_path: Path | str = DEFAULT_SEQ_CFG) -> dict[str, Any]:
    t0 = time.perf_counter()
    seq_cfg = load_seq_config(seq_cfg_path)
    out_dir = Path(seq_cfg["sequences_dir"])
    vocab_path = Path(seq_cfg["artifacts_dir"]) / "sequence_vocabs.json"
    vocabs = json.loads(vocab_path.read_text(encoding="utf-8"))

    ev_path = out_dir / "sampled_pre_purchase_events.parquet"
    ratios = [float(r) for r in seq_cfg["prefix_ratios"]]
    max_seq_len = int(seq_cfg["max_seq_len"])
    horizon_sec = int(seq_cfg["prediction_horizon_seconds"])

    df = pd.read_parquet(ev_path)
    splits = df["split_name"].unique().tolist()
    prefix_dir = out_dir / "prefixes"
    prefix_dir.mkdir(parents=True, exist_ok=True)

    summary_by_split: dict[str, Any] = {}
    total_prefixes = 0

    for split_name in splits:
        sub = df[df["split_name"] == split_name]
        # Extract numpy columns once for fast grouping (sorted by session_id, event_pos)
        sids = sub["session_id"].to_numpy()
        uids = sub["user_id"].to_numpy()
        targets = sub["target"].to_numpy()
        pre_lens = sub["pre_purchase_len"].to_numpy()
        first_p_ts = sub["first_purchase_ts"].to_numpy()
        ev_types = sub["event_type"].to_numpy()
        cat_l1 = sub["category_l1"].to_numpy()
        cat_l2 = sub["category_l2"].to_numpy()
        brands = sub["brand"].to_numpy()
        prices = sub["price"].to_numpy()
        zero_flags = sub["is_zero_price"].to_numpy()
        inter_secs = sub["inter_event_sec"].to_numpy()
        prod_ids = sub["product_id"].to_numpy()
        ts_epochs = sub["ts_epoch"].to_numpy()

        # Find session boundaries
        _, idx_starts = np.unique(sids, return_index=True)
        # np.unique sorts unique values; sub is already sorted by session_id, event_pos,
        # so sort idx_starts to preserve original order
        idx_starts = np.sort(idx_starts)
        idx_ends = np.append(idx_starts[1:], len(sids))

        records: list[dict[str, Any]] = []
        skipped_horizon = 0

        for start, end in zip(idx_starts, idx_ends):
            L = int(end - start)
            pre_len = int(pre_lens[start])
            # Sanity guard: materialize length must equal pre_purchase_len
            if L != pre_len or L < 5:
                continue

            tgt = int(targets[start])
            fp_ts = first_p_ts[start]
            fp_epoch = float(pd.Timestamp(fp_ts).timestamp()) if pd.notna(fp_ts) else None

            s_ev = ev_types[start:end]
            s_c1 = cat_l1[start:end]
            s_c2 = cat_l2[start:end]
            s_br = brands[start:end]
            s_pr = prices[start:end]
            s_zf = zero_flags[start:end]
            s_dt = inter_secs[start:end]
            s_pid = prod_ids[start:end]
            s_te = ts_epochs[start:end]

            for ratio in ratios:
                k = compute_prefix_len(pre_len, ratio)
                pred_epoch = float(s_te[k - 1])
                if tgt == 1 and fp_epoch is not None:
                    ttc = fp_epoch - pred_epoch
                    # Strictly within [0, 24h] future horizon (already guaranteed pre_purchase_pos > k)
                    if ttc < 0 or ttc > horizon_sec:
                        skipped_horizon += 1
                        continue
                else:
                    ttc = None

                enc = encode_prefix_slice(
                    s_ev, s_c1, s_c2, s_br, s_pr, s_zf, s_dt, s_pid, s_te,
                    k, max_seq_len, vocabs,
                )
                records.append({
                    "session_id": str(sids[start]),
                    "user_id": int(uids[start]),
                    "split_name": str(split_name),
                    "target": tgt,
                    "completion_ratio": ratio,
                    "pre_purchase_len": pre_len,
                    "prefix_len": k,
                    "prediction_ts_epoch": enc["prediction_ts_epoch"],
                    "prediction_horizon_sec": horizon_sec,
                    "time_to_purchase_sec": float(ttc) if ttc is not None else -1.0,
                    "seq_event_ids": enc["seq_event_ids"],
                    "seq_cat_l1_ids": enc["seq_cat_l1_ids"],
                    "seq_cat_l2_ids": enc["seq_cat_l2_ids"],
                    "seq_brand_ids": enc["seq_brand_ids"],
                    "seq_prices": enc["seq_prices"],
                    "seq_is_zero_price": enc["seq_is_zero_price"],
                    "seq_inter_event_sec": enc["seq_inter_event_sec"],
                    "seq_prod_cum_freq": enc["seq_prod_cum_freq"],
                })

        out_p = prefix_dir / f"{split_name}_prefixes.parquet"
        out_df = pd.DataFrame(records)
        table = pa.Table.from_pandas(out_df, preserve_index=False)
        pq.write_table(table, out_p, compression="zstd")

        pos_cnt = int(out_df["target"].sum()) if len(out_df) else 0
        total_prefixes += len(out_df)
        summary_by_split[split_name] = {
            "prefix_rows": len(out_df),
            "positive_rows": pos_cnt,
            "positive_rate_pct": round(100.0 * pos_cnt / len(out_df), 4) if len(out_df) else 0.0,
            "skipped_outside_24h_horizon": skipped_horizon,
            "by_ratio": {
                str(r): {
                    "count": int((out_df["completion_ratio"] == r).sum()),
                    "mean_prefix_len": round(float(out_df.loc[out_df["completion_ratio"] == r, "prefix_len"].mean()), 2),
                    "pos_rate_pct": round(100.0 * float(out_df.loc[out_df["completion_ratio"] == r, "target"].mean()), 4),
                }
                for r in ratios
            },
        }
        print(
            f"  Generated {split_name:12s}: {len(out_df):,} prefix rows "
            f"({pos_cnt:,} pos, skipped_horizon={skipped_horizon})",
            flush=True,
        )

    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    res = {
        "prefix_generation_seconds": round(time.perf_counter() - t0, 2),
        "process_rss_mb": round(rss_mb, 2),
        "total_prefixes": total_prefixes,
        "by_split": summary_by_split,
    }
    (PROJECT_ROOT / "results" / "prefix_generation_stats.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    return res


if __name__ == "__main__":
    generate_prefixes()
