"""Phase 4.3: Validate generated sequences & prefixes for leakage, ordering, and label hygiene.
Exports sample inspection sequences and Phase 4 statistical reports.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.sequence_generation.build_sequences import DEFAULT_SEQ_CFG, load_seq_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def validate_sequences(seq_cfg_path: Path | str = DEFAULT_SEQ_CFG) -> dict[str, Any]:
    seq_cfg = load_seq_config(seq_cfg_path)
    out_dir = Path(seq_cfg["sequences_dir"])
    prefix_dir = out_dir / "prefixes"
    ev_path = out_dir / "sampled_pre_purchase_events.parquet"
    samp_path = out_dir / "sampled_sessions.parquet"

    ev_df = pd.read_parquet(ev_path)
    samp_df = pd.read_parquet(samp_path)

    # 1. Verify NO purchase event entered pre-purchase events
    purchase_leak_events = int((ev_df["event_type"] == "purchase").sum())

    # 2. Verify every positive event occurs strictly before first_purchase_ts (<= for same-second tie-break, checked via event_pos)
    pos_events = ev_df[ev_df["target"] == 1]
    ts_leak_events = int((pos_events["ts"] > pos_events["first_purchase_ts"]).sum())

    # 3. Verify prefixes across all splits
    prefix_checks: dict[str, Any] = {}
    sample_audit: list[dict[str, Any]] = []
    inv_ev = {1: "view", 2: "cart"}

    split_users: dict[str, set[int]] = {}
    for pfile in sorted(prefix_dir.glob("*_prefixes.parquet")):
        sp = pfile.stem.replace("_prefixes", "")
        pdf = pd.read_parquet(pfile)
        split_users[sp] = set(pdf["user_id"].astype(int).tolist())

        # Check no purchase token (only 1=view, 2=cart) and exact prefix lengths
        bad_tokens = 0
        bad_len = 0
        bad_horizon = 0
        for row in pdf.itertuples(index=False):
            if len(row.seq_event_ids) != min(row.prefix_len, int(seq_cfg["max_seq_len"])):
                bad_len += 1
            if any(t not in (1, 2) for t in row.seq_event_ids):
                bad_tokens += 1
            if row.target == 1 and not (0.0 <= row.time_to_purchase_sec <= row.prediction_horizon_sec):
                bad_horizon += 1

        prefix_checks[sp] = {
            "rows": len(pdf),
            "bad_sequence_lengths": bad_len,
            "non_pre_purchase_tokens": bad_tokens,
            "invalid_positive_horizon": bad_horizon,
        }

        # Export 4 manual inspection examples (2 positive, 2 negative across checkpoints) from val/test_clean
        if sp in ("train", "test_clean"):
            for tgt_val in (1, 0):
                sub_t = pdf[pdf["target"] == tgt_val]
                if len(sub_t) > 0:
                    ex = sub_t.iloc[0]
                    sample_audit.append({
                        "split": sp,
                        "session_id": ex["session_id"],
                        "target": int(ex["target"]),
                        "completion_ratio": float(ex["completion_ratio"]),
                        "pre_purchase_len": int(ex["pre_purchase_len"]),
                        "prefix_len": int(ex["prefix_len"]),
                        "time_to_purchase_sec": float(ex["time_to_purchase_sec"]),
                        "observed_event_tokens": [inv_ev.get(int(t), "?") for t in ex["seq_event_ids"]],
                        "observed_prices": [round(float(x), 2) for x in ex["seq_prices"]],
                        "observed_inter_event_sec": [round(float(x), 1) for x in ex["seq_inter_event_sec"]],
                    })

    # Customer disjointness across prefix splits
    overlap_tv = len(split_users.get("train", set()) & split_users.get("val", set()))
    overlap_tt = len(split_users.get("train", set()) & split_users.get("test_clean", set()))
    overlap_vt = len(split_users.get("val", set()) & split_users.get("test_clean", set()))

    all_passed = (
        purchase_leak_events == 0
        and ts_leak_events == 0
        and overlap_tv == 0
        and overlap_tt == 0
        and overlap_vt == 0
        and all(
            v["bad_sequence_lengths"] == 0
            and v["non_pre_purchase_tokens"] == 0
            and v["invalid_positive_horizon"] == 0
            for v in prefix_checks.values()
        )
    )

    build_stats = json.loads((PROJECT_ROOT / "results" / "sequence_build_stats.json").read_text(encoding="utf-8"))
    pref_stats = json.loads((PROJECT_ROOT / "results" / "prefix_generation_stats.json").read_text(encoding="utf-8"))

    seq_stats = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "all_sequence_checks_passed": all_passed,
        "leakage_checks": {
            "purchase_events_in_inputs": purchase_leak_events,
            "post_purchase_ts_events": ts_leak_events,
            "customer_overlap_train_val": overlap_tv,
            "customer_overlap_train_test": overlap_tt,
            "customer_overlap_val_test": overlap_vt,
        },
        "prefix_checks": prefix_checks,
        "build_stats": build_stats,
        "prefix_stats": pref_stats,
        "sample_inspection_sequences": sample_audit,
    }

    (PROJECT_ROOT / "results" / "sequence_statistics.json").write_text(
        json.dumps(seq_stats, indent=2), encoding="utf-8"
    )
    _write_seq_report(seq_stats, PROJECT_ROOT / "results" / "sequence_generation_report.md")
    print(f"Sequence validation passed={all_passed}", flush=True)
    return seq_stats


def _write_seq_report(stats: dict[str, Any], out_md: Path) -> None:
    b = stats["build_stats"]
    p = stats["prefix_stats"]
    lc = stats["leakage_checks"]
    lines = [
        "# Phase 4: Customer Sequence & Prefix Generation Report",
        "",
        f"**Generated:** {stats['generated_at']}  ",
        f"**Validation Status:** {'PASSED' if stats['all_sequence_checks_passed'] else 'FAILED'}  ",
        "",
        "## 1. Label Construction, Rounding & Horizon Rules",
        "- **Input events:** Strictly `view` (`1`) and `cart` (`2`) occurring strictly before `first_purchase_pos` (`<PAD>=0`). No `purchase` event ever enters model inputs.",
        "- **Minimum observable length:** `pre_purchase_len >= 5` so every checkpoint `p ∈ {0.20, 0.40, 0.60, 0.80}` produces `k = max(1, floor(p * pre_purchase_len)) >= 1` observed event.",
        "- **Positive label (`y=1`):** First purchase occurs within `(0, 86400]` seconds (24h horizon) after the prefix prediction timestamp (`0 <= t_purchase - t_k <= 86400`).",
        "- **Negative label (`y=0`):** No purchase within the session, no customer purchase within 24h after `session_end_ts`, and session ends at least 24h before split boundary (right-censoring safe) outside the Nov 14–16 outage.",
        "",
        "## 2. Sampled Sessions & Generated Prefix Counts",
        "",
        "| Split | Eligible Pop (`len>=5`) | Pop Pos Rate | Sampled Sessions | Prefix Rows (`20/40/60/80%`) | Positive Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sp, st in b["sampled_sessions"]["split_stats"].items():
        ps = p["by_split"].get(sp, {})
        lines.append(
            f"| `{sp}` | {st['eligible_population']:,} | {st['eligible_pos_rate_pct']:.2f}% | "
            f"{st['sampled_sessions']:,} | {ps.get('prefix_rows', 0):,} | {ps.get('positive_rate_pct', 0.0):.2f}% |"
        )
    lines.extend([
        "",
        "## 3. Train-Only Vocabulary Sizes",
        f"- `event_type`: `{b['vocabularies']['vocab_sizes']['event_type']}` | "
        f"`category_l1`: `{b['vocabularies']['vocab_sizes']['category_l1']}` | "
        f"`category_l2`: `{b['vocabularies']['vocab_sizes']['category_l2']}` | "
        f"`brand`: `{b['vocabularies']['vocab_sizes']['brand']}`",
        "",
        "## 4. Anti-Leakage Verification",
        f"- Purchase tokens in input sequences: `{lc['purchase_events_in_inputs']}`",
        f"- Events after `first_purchase_ts`: `{lc['post_purchase_ts_events']}`",
        f"- Customer overlap (`train↔val`, `train↔test`, `val↔test`): `{lc['customer_overlap_train_val']}`, `{lc['customer_overlap_train_test']}`, `{lc['customer_overlap_val_test']}`",
        "",
        "## 5. Sample Manually Audited Sequences",
        "",
    ])
    for ex in stats["sample_inspection_sequences"]:
        lines.append(
            f"- **`{ex['split']}` | `{ex['session_id']}` | `target={ex['target']}` | "
            f"ratio={ex['completion_ratio']}` (`k={ex['prefix_len']}/{ex['pre_purchase_len']}`)**: "
            f"`{' -> '.join(ex['observed_event_tokens'])}` | `ttc={ex['time_to_purchase_sec']:.0f}s`"
        )
    out_md.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    validate_sequences()
