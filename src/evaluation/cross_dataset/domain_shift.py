"""Phase 13 Step 13.7: Quantitative Domain Shift Analysis (REES46 vs Retailrocket)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def compute_psi_and_jsd(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> tuple[float, float]:
    """Compute Population Stability Index (PSI) and base-2 Jensen-Shannon Divergence on reference quantile bins."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) == 0 or len(c) == 0:
        return 0.0, 0.0

    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(r, qs)
    edges = np.unique(edges)
    if len(edges) < 2:
        # Degenerate constant feature on reference; compare equality mass
        val = float(edges[0])
        p_eq_r = float(np.mean(r == val))
        p_eq_c = float(np.mean(c == val))
        rp = np.array([max(eps, p_eq_r), max(eps, 1.0 - p_eq_r)])
        cp = np.array([max(eps, p_eq_c), max(eps, 1.0 - p_eq_c)])
        rp /= rp.sum()
        cp /= cp.sum()
        psi = float(np.sum((cp - rp) * np.log(cp / rp)))
        jsd = float(jensenshannon(rp, cp, base=2) ** 2)
        return round(psi, 6), round(jsd, 6)

    edges[0] = -np.inf
    edges[-1] = np.inf
    rc, _ = np.histogram(r, bins=edges)
    cc, _ = np.histogram(c, bins=edges)
    rp = np.maximum(eps, rc / max(1, len(r)))
    cp = np.maximum(eps, cc / max(1, len(c)))
    rp /= rp.sum()
    cp /= cp.sum()

    psi = float(np.sum((cp - rp) * np.log(cp / rp)))
    jsd = float(jensenshannon(rp, cp, base=2) ** 2)
    return round(psi, 6), round(jsd, 6)


def run_domain_shift_analysis(
    rees_v3_dir: Path = REES_V3_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    out_dir: Path = CROSS_OUT_DIR,
    sample_n: int = 80000,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    common_cols: list[str] = schema["common_cols"]

    rees_te = pd.read_parquet(rees_v3_dir / "test_clean_features_v3.parquet", columns=["target", "completion_ratio", "prefix_len", *common_cols])
    rr_te = pd.read_parquet(rr_proc_dir / "test_rr_features.parquet", columns=["target", "completion_ratio", "prefix_len", *common_cols])

    rng = np.random.default_rng(seed)
    if len(rees_te) > sample_n:
        idx_r = np.sort(rng.choice(len(rees_te), size=sample_n, replace=False))
        rees_s = rees_te.iloc[idx_r].reset_index(drop=True)
    else:
        rees_s = rees_te

    rr_s = rr_te  # Retailrocket test is already compact (~36k rows)

    feature_shifts: list[dict[str, Any]] = []
    for col in common_cols:
        vr = rees_s[col].to_numpy(dtype=np.float64)
        vc = rr_s[col].to_numpy(dtype=np.float64)
        psi, jsd = compute_psi_and_jsd(vr, vc, n_bins=10)
        ks_stat, ks_p = ks_2samp(vr, vc)
        sev = "negligible" if psi < 0.10 else ("moderate" if psi < 0.25 else "severe")
        feature_shifts.append({
            "feature": col,
            "psi": psi,
            "jsd": jsd,
            "ks_stat": round(float(ks_stat), 6),
            "ks_pvalue": float(ks_p),
            "shift_severity": sev,
            "rees_mean": round(float(np.mean(vr)), 5),
            "rees_median": round(float(np.median(vr)), 5),
            "rr_mean": round(float(np.mean(vc)), 5),
            "rr_median": round(float(np.median(vc)), 5),
        })

    feature_shifts.sort(key=lambda d: d["psi"], reverse=True)
    psis = np.array([d["psi"] for d in feature_shifts])
    jsds = np.array([d["jsd"] for d in feature_shifts])
    kss = np.array([d["ks_stat"] for d in feature_shifts])

    compat = json.loads((out_dir / "dataset_compatibility_report.json").read_text(encoding="utf-8"))
    ext_prof = json.loads((out_dir / "external_dataset_profile.json").read_text(encoding="utf-8"))
    ev_bd = compat["raw_statistics"]["event_breakdown"]

    report = {
        "n_common_features_analyzed": len(common_cols),
        "rees_sample_n": int(len(rees_s)),
        "retailrocket_test_n": int(len(rr_s)),
        "macro_dataset_shifts": {
            "purchase_prevalence_eligible": {
                "rees46_test_clean": round(float(rees_te["target"].mean()), 6),
                "retailrocket_test": round(float(rr_te["target"].mean()), 6),
                "retailrocket_eligible_overall": ext_prof.get("eligible_positive_rate"),
            },
            "event_mix_raw": {
                "rees46_baseline": {"view_pct": 93.75, "cart_pct": 5.01, "purchase_pct": 1.24},
                "retailrocket": {
                    "view_pct": ev_bd.get("view", {}).get("pct"),
                    "cart_pct": ev_bd.get("addtocart", {}).get("pct"),
                    "purchase_pct": ev_bd.get("transaction", {}).get("pct"),
                },
            },
            "missing_category_event_pct": {
                "rees46": 32.21,
                "retailrocket": round(float(ext_prof.get("missing_category_event_rate", 0.0) * 100.0), 2),
            },
            "median_prefix_len": {
                "rees46_test_clean": float(rees_s["prefix_len"].median()),
                "retailrocket_test": float(rr_s["prefix_len"].median()),
            },
            "mean_cart_share": {
                "rees46_test_clean": round(float(rees_s["cart_share"].mean()), 5),
                "retailrocket_test": round(float(rr_s["cart_share"].mean()), 5),
            },
        },
        "summary_distribution_shifts": {
            "mean_psi": round(float(psis.mean()), 5),
            "median_psi": round(float(np.median(psis)), 5),
            "max_psi": round(float(psis.max()), 5),
            "mean_jsd": round(float(jsds.mean()), 5),
            "mean_ks": round(float(kss.mean()), 5),
            "n_negligible_psi_lt_0_10": int((psis < 0.10).sum()),
            "n_moderate_psi_0_10_to_0_25": int(((psis >= 0.10) & (psis < 0.25)).sum()),
            "n_severe_psi_ge_0_25": int((psis >= 0.25).sum()),
        },
        "top_20_shifted_features": feature_shifts[:20],
        "most_invariant_15_features": sorted(feature_shifts, key=lambda d: d["psi"])[:15],
        "all_feature_shifts": feature_shifts,
    }
    (out_dir / "domain_shift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
