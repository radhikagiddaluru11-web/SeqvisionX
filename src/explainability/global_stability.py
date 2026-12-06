"""Phase 11.6: Global Feature Ranking & Attribution Stability Across Baselines, Prefixes & Subsets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.explainability.baseline_compatibility import ROBUST_OUT_DIR, safe_spearman


def _global_ranking(feat_matrix: np.ndarray, feat_names: list[str]) -> list[dict[str, Any]]:
    mean_abs = np.mean(np.abs(feat_matrix), axis=0)
    mean_signed = np.mean(feat_matrix, axis=0)
    rows = [
        {
            "feature": feat_names[j],
            "mean_abs_attr": float(mean_abs[j]),
            "mean_signed_attr": float(mean_signed[j]),
        }
        for j in range(len(feat_names))
    ]
    rows.sort(key=lambda d: d["mean_abs_attr"], reverse=True)
    for rk, r in enumerate(rows, start=1):
        r["rank"] = rk
    return rows


def _compare_rankings(
    ref_rows: list[dict[str, Any]],
    alt_rows: list[dict[str, Any]],
    feat_names: list[str],
) -> dict[str, Any]:
    ref_score = {r["feature"]: r["mean_abs_attr"] for r in ref_rows}
    alt_score = {r["feature"]: r["mean_abs_attr"] for r in alt_rows}
    a = np.array([ref_score[f] for f in feat_names], dtype=np.float64)
    b = np.array([alt_score[f] for f in feat_names], dtype=np.float64)
    rho = safe_spearman(a, b)

    top5_ref = set(r["feature"] for r in ref_rows[:5])
    top5_alt = set(r["feature"] for r in alt_rows[:5])
    top10_ref = set(r["feature"] for r in ref_rows[:10])
    top10_alt = set(r["feature"] for r in alt_rows[:10])
    return {
        "spearman_rank_corr": round(rho, 5),
        "top5_overlap_count": len(top5_ref & top5_alt),
        "top5_overlap_ratio": round(len(top5_ref & top5_alt) / 5.0, 4),
        "top10_overlap_count": len(top10_ref & top10_alt),
        "top10_overlap_ratio": round(len(top10_ref & top10_alt) / 10.0, 4),
    }


def run_global_stability_analysis(
    feat_names: list[str],
    val_meta: pd.DataFrame,
    full_run_100: dict[str, Any],
    baseline_runs: dict[str, dict[str, Any]],
    out_dir: Path | str = ROBUST_OUT_DIR,
) -> dict[str, Any]:
    """Compare global top-20 rankings across N=1,000 cohort, baselines, prefix lengths, & val subsets."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    F_full = full_run_100["hybrid_feature_attributions"]  # [1000, 89]
    n = len(F_full)
    full_rows = _global_ranking(F_full, feat_names)

    # Subsets: split-half validation subsets (even vs odd indices -> stratified halves)
    sub_a = F_full[0::2]
    sub_b = F_full[1::2]
    rows_a = _global_ranking(sub_a, feat_names)
    rows_b = _global_ranking(sub_b, feat_names)

    # Prefix length / stage partitions
    lens = val_meta["prefix_len"].to_numpy(dtype=int)
    stages = val_meta["stage"].astype(str).to_numpy()

    stage_rankings: dict[str, list[dict[str, Any]]] = {}
    for st in ("20%", "40%", "60%", "80%"):
        m_st = stages == st
        if m_st.sum() > 0:
            stage_rankings[st] = _global_ranking(F_full[m_st], feat_names)

    short_rows = _global_ranking(F_full[lens <= 4], feat_names)
    long_rows = _global_ranking(F_full[lens > 4], feat_names)

    # Baseline configurations (on n=300 cohort)
    base_rankings = {
        cfg: _global_ranking(run["hybrid_feature_attributions"], feat_names)
        for cfg, run in baseline_runs.items()
    }
    nat_300 = base_rankings["train_reference"]

    comparisons = {
        "split_half_A_vs_B": _compare_rankings(rows_a, rows_b, feat_names),
        "short_k_le_4_vs_long_k_gt_4": _compare_rankings(short_rows, long_rows, feat_names),
        "stage_20_vs_80": _compare_rankings(stage_rankings["20%"], stage_rankings["80%"], feat_names),
        "stage_40_vs_80": _compare_rankings(stage_rankings["40%"], stage_rankings["80%"], feat_names),
        "stage_60_vs_80": _compare_rankings(stage_rankings["60%"], stage_rankings["80%"], feat_names),
        "baseline_padding_aware_vs_native": _compare_rankings(nat_300, base_rankings["padding_aware_median"], feat_names),
        "baseline_zero_vs_native": _compare_rankings(nat_300, base_rankings["zero"], feat_names),
        "baseline_shared_ref_vs_native": _compare_rankings(nat_300, base_rankings["shared_customer_ref"], feat_names),
    }

    # Track per-feature rank shifts between Native, Shared Ref, Zero, 20%, and 80%
    rank_nat = {r["feature"]: r["rank"] for r in nat_300}
    rank_sh = {r["feature"]: r["rank"] for r in base_rankings["shared_customer_ref"]}
    rank_zero = {r["feature"]: r["rank"] for r in base_rankings["zero"]}
    rank_20 = {r["feature"]: r["rank"] for r in stage_rankings["20%"]}
    rank_80 = {r["feature"]: r["rank"] for r in stage_rankings["80%"]}

    feature_stability_rows = []
    for r in full_rows[:25]:
        fn = r["feature"]
        base_ranks = [rank_nat[fn], rank_sh[fn], rank_zero[fn]]
        stage_ranks = [rank_20[fn], rank_80[fn]]
        feature_stability_rows.append({
            "feature": fn,
            "full_rank": r["rank"],
            "mean_abs_attr": round(r["mean_abs_attr"], 6),
            "mean_signed_attr": round(r["mean_signed_attr"], 6),
            "native_rank_n300": rank_nat[fn],
            "shared_ref_rank_n300": rank_sh[fn],
            "zero_rank_n300": rank_zero[fn],
            "stage_20_rank": rank_20[fn],
            "stage_80_rank": rank_80[fn],
            "max_baseline_rank_shift": max(base_ranks) - min(base_ranks),
            "max_stage_rank_shift": max(stage_ranks) - min(stage_ranks),
        })

    consistently_high = [r["feature"] for r in feature_stability_rows[:12] if r["max_baseline_rank_shift"] <= 5 and r["max_stage_rank_shift"] <= 10]
    baseline_sensitive = [r["feature"] for r in feature_stability_rows if r["max_baseline_rank_shift"] >= 8]

    lines = [
        f"# Phase 11.6: Global Hybrid Explanation Stability Report (`N={n}` Validation Prefixes)",
        "",
        "## 1. Global Rank Stability Across Baselines, Subsets & Prefix Stages",
        "",
        "| Comparison | Spearman Rank Corr (`rho`) | Top-5 Overlap | Top-10 Overlap |",
        "|---|---:|---:|---:|",
    ]
    for cname, cm in comparisons.items():
        lines.append(
            f"| `{cname}` | {cm['spearman_rank_corr']:.5f} | {cm['top5_overlap_count']}/5 ({cm['top5_overlap_ratio']:.0%}) | {cm['top10_overlap_count']}/10 ({cm['top10_overlap_ratio']:.0%}) |"
        )

    lines.extend([
        "",
        "## 2. Top 20 Global Features (`mean |Phi_feat|`, Native Baseline, `N=1,000`)",
        "",
        "| Rank | Feature | Mean `|Attr|` | Mean Signed | Native (`n=300`) | Shared Ref | Zero IG | `20%` Stage | `80%` Stage | Max Base Shift |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in feature_stability_rows[:20]:
        lines.append(
            f"| {row['full_rank']} | `{row['feature']}` | {row['mean_abs_attr']:.5f} | {row['mean_signed_attr']:+.5f} "
            f"| #{row['native_rank_n300']} | #{row['shared_ref_rank_n300']} | #{row['zero_rank_n300']} "
            f"| #{row['stage_20_rank']} | #{row['stage_80_rank']} | ±{row['max_baseline_rank_shift']} |"
        )

    lines.extend([
        "",
        "## 3. Stability Classification",
        f"- **Consistently Dominant Features:** {', '.join('`' + f + '`' for f in consistently_high) or 'None meeting <=5 base & <=10 stage rank shift'}",
        f"- **Baseline-Sensitive Features (`shift >= 8`):** {', '.join('`' + f + '`' for f in baseline_sensitive) or 'None in top-25'}",
        "- **Scope Caveat:** Importance rankings characterize statistical sensitivity on the REES46 validation distribution and should not be claimed as universal e-commerce importance across external domains.",
    ])
    (out_path / "global_stability_report.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "top20_features": feature_stability_rows[:20],
        "comparisons": comparisons,
        "consistently_high": consistently_high,
        "baseline_sensitive": baseline_sensitive,
        "feature_stability_rows": feature_stability_rows,
    }
