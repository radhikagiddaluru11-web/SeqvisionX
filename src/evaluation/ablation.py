"""Phase 9.3: Ablation studies (EASP-Net components & feature groups) and robustness experiments."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score

from src.evaluation.metrics import compute_classification_metrics, find_optimal_f1_threshold
from src.feature_engineering.feature_validation import (
    ALL_FEATURE_COLS,
    BEHAVIOURAL_AND_PRICE_COLS,
    SEQUENTIAL_COLS,
    TEMPORAL_COLS,
)
from src.models.easp_net import EASPNet
from src.models.seq_backbone import load_sequence_split_tensors
from src.training.train_proposed import predict_torch_model, set_seed, train_torch_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_feature_group_ablations() -> dict[str, Any]:
    """Train LightGBM (same best val-tuned params) with each causal feature group removed."""
    feat_dir = PROJECT_ROOT / "datasets" / "processed" / "features"
    base_res = json.loads((PROJECT_ROOT / "results" / "baseline_results.json").read_text(encoding="utf-8"))
    bp = base_res["models"]["lightgbm"]["best_params"]

    df_tr = pd.read_parquet(feat_dir / "train_features.parquet")
    df_va = pd.read_parquet(feat_dir / "val_features.parquet")
    df_te = pd.read_parquet(feat_dir / "test_clean_features.parquet")

    y_tr = df_tr["target"].to_numpy(dtype=int)
    y_va = df_va["target"].to_numpy(dtype=int)
    y_te = df_te["target"].to_numpy(dtype=int)
    spw = float(bp["scale_pos_weight"])

    subsets = {
        "all_features_62": ALL_FEATURE_COLS,
        "without_sequential_40": [c for c in ALL_FEATURE_COLS if c not in SEQUENTIAL_COLS],
        "without_temporal_50": [c for c in ALL_FEATURE_COLS if c not in TEMPORAL_COLS],
        "without_behavioural_price_34": [c for c in ALL_FEATURE_COLS if c not in BEHAVIOURAL_AND_PRICE_COLS],
    }

    def _lgb_pr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(y_true, y_pred)), True)

    out: dict[str, Any] = {}
    for label, cols in subsets.items():
        clf = lgb.LGBMClassifier(
            n_estimators=400,
            num_leaves=int(bp["num_leaves"]),
            learning_rate=float(bp["learning_rate"]),
            min_child_samples=int(bp["min_child_samples"]),
            subsample=float(bp["subsample"]),
            subsample_freq=1,
            colsample_bytree=float(bp["colsample_bytree"]),
            scale_pos_weight=spw,
            metric="None",
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        clf.fit(
            df_tr[cols].to_numpy(dtype=np.float32), y_tr,
            eval_set=[(df_va[cols].to_numpy(dtype=np.float32), y_va)],
            eval_metric=_lgb_pr,
            callbacks=[lgb.early_stopping(30, first_metric_only=True, verbose=False)],
        )
        va_p = clf.predict_proba(df_va[cols].to_numpy(dtype=np.float32))[:, 1]
        th = find_optimal_f1_threshold(y_va, va_p)
        te_p = clf.predict_proba(df_te[cols].to_numpy(dtype=np.float32))[:, 1]
        out[label] = compute_classification_metrics(y_te, te_p, th)
        out[label]["num_features"] = len(cols)
        print(f"  Feature ablation [{label:30s}]: PR-AUC={out[label]['pr_auc']:.4f}, F1={out[label]['f1']:.4f}", flush=True)
    return out


def run_easp_architecture_ablations() -> dict[str, Any]:
    """Controlled ablation on EASP-Net components using a reproducible 120k train / 40k val / 80k test subset."""
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "model_configs.yaml").read_text(encoding="utf-8"))
    cfg_ab = json.loads(json.dumps(cfg))
    cfg_ab["neural"]["max_epochs"] = 7
    cfg_ab["neural"]["patience"] = 2

    vocabs = json.loads(Path(cfg["vocab_path"]).read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}
    seq_dir = Path(cfg["sequences_dir"])
    feat_dir = Path(cfg["features_dir"])
    max_len = int(cfg["neural"]["max_seq_len"])
    torch.set_num_threads(int(cfg["neural"]["num_torch_threads"]))

    def _subset_tensors(tdict: dict[str, torch.Tensor], max_n: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(42)
        n = len(tdict["target"])
        idx = torch.from_numpy(np.sort(rng.choice(n, size=min(max_n, n), replace=False)))
        return {k: v[idx] for k, v in tdict.items()}

    tr_full, _ = load_sequence_split_tensors(seq_dir / "train_prefixes.parquet", feat_dir / "train_features_scaled.parquet", ALL_FEATURE_COLS, max_len)
    va_full, _ = load_sequence_split_tensors(seq_dir / "val_prefixes.parquet", feat_dir / "val_features_scaled.parquet", ALL_FEATURE_COLS, max_len)
    te_full, _ = load_sequence_split_tensors(seq_dir / "test_clean_prefixes.parquet", feat_dir / "test_clean_features_scaled.parquet", ALL_FEATURE_COLS, max_len)

    tr_s = _subset_tensors(tr_full, 120000)
    va_s = _subset_tensors(va_full, 40000)
    te_s = _subset_tensors(te_full, 80000)
    del tr_full, va_full, te_full

    y_va = va_s["target"].numpy().astype(int)
    y_te = te_s["target"].numpy().astype(int)
    ncfg = cfg_ab["neural"]
    ecfg = cfg_ab["easp_net"]

    variants = [
        ("full_easp_net_gru_tree", dict(backbone_type="gru", use_seq_branch=True, use_tab_branch=True, use_adaptive_gate=True, use_tree_head=True)),
        ("ablate_no_sequence_branch", dict(backbone_type="gru", use_seq_branch=False, use_tab_branch=True, use_adaptive_gate=False, use_tree_head=True)),
        ("ablate_no_tabular_branch", dict(backbone_type="gru", use_seq_branch=True, use_tab_branch=False, use_adaptive_gate=False, use_tree_head=True)),
        ("ablate_concat_no_gate", dict(backbone_type="gru", use_seq_branch=True, use_tab_branch=True, use_adaptive_gate=False, use_tree_head=True)),
        ("ablate_linear_head_no_tree", dict(backbone_type="gru", use_seq_branch=True, use_tab_branch=True, use_adaptive_gate=True, use_tree_head=False)),
        ("variant_transformer_backbone", dict(backbone_type="transformer", use_seq_branch=True, use_tab_branch=True, use_adaptive_gate=True, use_tree_head=True)),
    ]

    results: dict[str, Any] = {}
    for vname, kwargs in variants:
        set_seed(42)
        model = EASPNet(
            vocab_sizes, tabular_dim=len(ALL_FEATURE_COLS),
            d_model=int(ncfg["d_model"]), hidden_dim=int(ncfg["hidden_dim"]),
            num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
            max_seq_len=max_len, bottleneck_dim=int(ecfg["bottleneck_dim"]),
            num_trees=int(ecfg["num_trees"]), tree_depth=int(ecfg["tree_depth"]),
            **kwargs,
        )
        model, tr_info = train_torch_model(vname, model, tr_s, va_s, cfg_ab, seed=42, is_easp=True)
        tau = float(tr_info["best_tau"])
        va_p = predict_torch_model(model, va_s, batch_size=4096, tau=tau, is_easp=True)
        th = find_optimal_f1_threshold(y_va, va_p)
        te_p = predict_torch_model(model, te_s, batch_size=4096, tau=tau, is_easp=True)
        m = compute_classification_metrics(y_te, te_p, th)
        m["fit_seconds"] = tr_info["fit_seconds"]
        m["num_parameters"] = tr_info["num_parameters"]
        results[vname] = m
        print(f"  EASP ablation [{vname:30s}]: PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}, F1={m['f1']:.4f}", flush=True)

    return results


def run_robustness_experiments() -> dict[str, Any]:
    """Evaluate robustness across prefix length cohorts, missing metadata stress, and outage shift."""
    feat_dir = PROJECT_ROOT / "datasets" / "processed" / "features"
    pred_dir = PROJECT_ROOT / "results" / "predictions"
    df_te = pd.read_parquet(feat_dir / "test_clean_features.parquet")
    lgb_model = joblib.load(PROJECT_ROOT / "checkpoints" / "baselines" / "lightgbm.joblib")
    base_res = json.loads((PROJECT_ROOT / "results" / "baseline_results.json").read_text(encoding="utf-8"))
    lgb_th = float(base_res["models"]["lightgbm"]["val_metrics"]["threshold"])

    # 1. Missing category/brand stress test (simulate 100% uncatalogued products on test_clean)
    X_te = df_te[ALL_FEATURE_COLS].to_numpy(dtype=np.float32)
    y_te = df_te["target"].to_numpy(dtype=int)
    X_masked = X_te.copy()
    idx_mc = ALL_FEATURE_COLS.index("missing_cat_ratio")
    idx_mb = ALL_FEATURE_COLS.index("missing_brand_ratio")
    X_masked[:, idx_mc] = 1.0
    X_masked[:, idx_mb] = 1.0
    p_clean = lgb_model.predict_proba(X_te)[:, 1]
    p_masked = lgb_model.predict_proba(X_masked)[:, 1]

    # 2. Prefix-length regime cohorts (short <=3, medium 4-10, long >10) on LightGBM & EASP-Net
    plens = df_te["prefix_len"].to_numpy(dtype=int)
    easp_pred = pd.read_parquet(pred_dir / "proposed" / "easp_net_test_clean.parquet")
    prop_res = json.loads((PROJECT_ROOT / "results" / "proposed_results.json").read_text(encoding="utf-8"))
    easp_th = float(prop_res["models"]["easp_net"]["val_metrics"]["threshold"])

    cohorts = {
        "short_k_le_3": plens <= 3,
        "medium_k_4_to_10": (plens >= 4) & (plens <= 10),
        "long_k_gt_10": plens > 10,
    }
    cohort_metrics: dict[str, Any] = {}
    for cname, mask in cohorts.items():
        cohort_metrics[cname] = {
            "lightgbm": compute_classification_metrics(y_te[mask], p_clean[mask], lgb_th),
            "easp_net": compute_classification_metrics(
                easp_pred["target"].to_numpy(dtype=int)[mask],
                easp_pred["prob"].to_numpy(dtype=float)[mask],
                easp_th,
            ),
        }

    return {
        "missing_metadata_stress_lightgbm": {
            "clean": compute_classification_metrics(y_te, p_clean, lgb_th),
            "all_cat_brand_missing": compute_classification_metrics(y_te, p_masked, lgb_th),
        },
        "prefix_length_cohorts": cohort_metrics,
    }


def run_all_ablations() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("Running Phase 9.3a: Feature group removal ablations...", flush=True)
    fg = run_feature_group_ablations()
    print("Running Phase 9.3b: EASP-Net architecture ablations...", flush=True)
    ea = run_easp_architecture_ablations()
    print("Running Phase 9.3c: Robustness stress tests...", flush=True)
    rb = run_robustness_experiments()
    out = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "feature_group_ablations": fg,
        "easp_net_ablations": ea,
        "robustness": rb,
    }
    (PROJECT_ROOT / "results" / "ablation_and_robustness.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_all_ablations()
