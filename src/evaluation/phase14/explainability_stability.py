"""Phase 14 Section 12: Explainability Stability Across Architectures, Seeds, Stages & Baselines (Val Only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src.evaluation.cross_dataset.explainability_transfer import (
    _compute_treeshap_matrix,
    _stratified_sample_indices,
)
from src.evaluation.phase14.feature_ablation import partition_v3_features
from src.optimization.optimized_models import EASPNetV2
from src.optimization.phase10_models_and_ensembles import _load_v3_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


def _rank_metrics(imp_a: np.ndarray, imp_b: np.ndarray, cols: list[str]) -> dict[str, Any]:
    rho, p_r = spearmanr(imp_a, imp_b)
    tau, p_t = kendalltau(imp_a, imp_b)
    t5_a = {cols[i] for i in np.argsort(-imp_a)[:5]}
    t5_b = {cols[i] for i in np.argsort(-imp_b)[:5]}
    t10_a = {cols[i] for i in np.argsort(-imp_a)[:10]}
    t10_b = {cols[i] for i in np.argsort(-imp_b)[:10]}
    return {
        "spearman_rho": round(float(rho), 5),
        "spearman_pvalue": float(p_r),
        "kendall_tau": round(float(tau), 5),
        "top5_overlap": len(t5_a & t5_b),
        "top5_overlap_features": sorted(t5_a & t5_b),
        "top10_overlap": len(t10_a & t10_b),
        "top10_overlap_features": sorted(t10_a & t10_b),
    }


def _easp_tabular_and_event_ig(
    model: EASPNetV2,
    va_t: dict[str, torch.Tensor],
    sample_idx: np.ndarray,
    tau: float,
    baseline_tab: torch.Tensor | None = None,
    m_steps: int = 16,
) -> dict[str, Any]:
    """Compute EASPNetV2 Integrated Gradients over sequence embeddings & tabular inputs."""
    model.eval()
    alphas = np.linspace(1.0 / m_steps, 1.0, m_steps, dtype=np.float32)
    tab_ig_list = []
    view_igs, cart_igs, last3_shares = [], [], []

    for i in sample_idx:
        ev = va_t["event_ids"][i : i + 1]
        c1 = va_t["cat1_ids"][i : i + 1]
        c2 = va_t["cat2_ids"][i : i + 1]
        br = va_t["brand_ids"][i : i + 1]
        cont = va_t["cont_feats"][i : i + 1]
        mask = va_t["mask"][i : i + 1]
        tab = va_t["tabular"][i : i + 1]
        plen = va_t["prefix_len"][i : i + 1]
        L = int(mask.sum().item())

        with torch.no_grad():
            emb_seq = model.seq_encoder(ev, c1, c2, br, cont)
        base_seq = torch.zeros_like(emb_seq)
        base_tab = torch.zeros_like(tab) if baseline_tab is None else baseline_tab.clone()
        grad_seq_acc = torch.zeros_like(emb_seq)
        grad_tab_acc = torch.zeros_like(tab)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()

        for a in alphas:
            xs = (base_seq + float(a) * (emb_seq - base_seq)).detach().requires_grad_(True)
            xt = (base_tab + float(a) * (tab - base_tab)).detach().requires_grad_(True)
            packed = torch.nn.utils.rnn.pack_padded_sequence(xs, lengths, batch_first=True, enforce_sorted=False)
            out_p, _ = model.rnn(packed)
            h, _ = torch.nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=xs.size(1))
            attn_pool, _ = model.attn(h, mask)
            l_idx = (mask.sum(dim=1).clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
            last_h = h.gather(dim=1, index=l_idx).squeeze(1)
            h_seq = model.seq_proj(torch.cat([attn_pool, last_h], dim=-1))
            h_tab = model.tab_norm(model.tab_skip(xt) + model.tab_mlp(xt))
            norm_len = (torch.log1p(plen) / np.log1p(model.max_seq_len)).unsqueeze(-1)
            gate = model.gate_net(torch.cat([h_seq, h_tab, norm_len], dim=-1))
            u = gate * h_seq + (1.0 - gate) * h_tab
            skip_logit = model.direct_linear(torch.cat([u, xt], dim=-1)).squeeze(-1)
            c = model.bottleneck(u)
            tree_out = model.tree_head(c, tau=tau)
            logit_out = skip_logit + model.tree_residual_weight * tree_out["logits"]
            gs, gt = torch.autograd.grad(logit_out.sum(), [xs, xt])
            grad_seq_acc += gs
            grad_tab_acc += gt

        ig_tab = ((tab - base_tab) * (grad_tab_acc / m_steps)).abs().squeeze(0).detach().numpy()
        tab_ig_list.append(ig_tab)
        ig_seq = ((emb_seq - base_seq) * (grad_seq_acc / m_steps)).abs().sum(dim=-1).squeeze(0)[:L].detach().numpy()
        ev_np = ev.squeeze(0)[:L].numpy()
        for t_i in range(L):
            if ev_np[t_i] == 1:
                view_igs.append(float(ig_seq[t_i]))
            elif ev_np[t_i] == 2:
                cart_igs.append(float(ig_seq[t_i]))
        last3_shares.append(float(ig_seq[-min(3, L):].sum()) / (float(ig_seq.sum()) + 1e-12))

    mean_v = float(np.mean(view_igs)) if view_igs else 0.0
    mean_c = float(np.mean(cart_igs)) if cart_igs else 0.0
    return {
        "mean_abs_tab_ig": np.mean(np.vstack(tab_ig_list), axis=0),
        "mean_abs_view_ig": round(mean_v, 6),
        "mean_abs_cart_ig": round(mean_c, 6),
        "cart_to_view_ratio": round(mean_c / max(mean_v, 1e-9), 3),
        "last3_steps_share_pct": round(100.0 * float(np.mean(last3_shares)), 2),
    }


def run_explainability_stability(
    out_dir: Path = P14_OUT_DIR,
    n_shap_samples: int = 2500,
    n_ig_samples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Assess explainability consistency across architectures, seeds, stages, ablations & IG baselines (val only)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 14 SECTION 12: EXPLAINABILITY STABILITY AUDIT (VAL ONLY) ===", flush=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols = list(schema["v3_pruned_cols"])
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    va_raw = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", "completion_ratio", *feat_cols])
    va_sc = pd.read_parquet(REES_V3_DIR / "val_features_v3_scaled.parquet", columns=feat_cols)
    y_va = va_raw["target"].to_numpy(dtype=int)

    shap_idx = _stratified_sample_indices(y_va, n_shap_samples, seed=seed)
    X_shap = va_raw.iloc[shap_idx][feat_cols].to_numpy(dtype=np.float32)
    X_shap_sc = np.clip(va_sc.iloc[shap_idx][feat_cols].to_numpy(dtype=np.float32), -20.0, 20.0)
    ratios_shap = va_raw.iloc[shap_idx]["completion_ratio"].to_numpy(dtype=float)

    # 1. Cross-Architecture Feature Importance Stability (LGBM, XGB, LogReg, EASP-Net IG)
    lgbm_v3 = joblib.load(P10_CKPT_DIR / "p10_lgbm_v3.joblib")
    xgb_v3 = joblib.load(P10_CKPT_DIR / "p10_xgb_v3.joblib")
    sv_lgb = _compute_treeshap_matrix(lgbm_v3, X_shap)
    sv_xgb = _compute_treeshap_matrix(xgb_v3, X_shap)
    imp_lgb = np.mean(np.abs(sv_lgb), axis=0)
    imp_xgb = np.mean(np.abs(sv_xgb), axis=0)

    # Linear SHAP on val_scaled (trained strictly on REES train_scaled)
    tr_sc = pd.read_parquet(REES_V3_DIR / "train_features_v3_scaled.parquet", columns=["target", *feat_cols])
    lr = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    lr.fit(np.clip(tr_sc[feat_cols].to_numpy(dtype=np.float32), -20.0, 20.0), tr_sc["target"].to_numpy(dtype=int))
    imp_lr = np.mean(np.abs((X_shap_sc - X_shap_sc.mean(axis=0)) * lr.coef_[0]), axis=0)
    del tr_sc

    # EASP-Net IG (zero vs mean_val baseline)
    va_t, _ = _load_v3_tensors("val", feat_cols, max_seq_len=50)
    easp_ckpt = torch.load(P10_CKPT_DIR / "p10_easp_net_v3.pt", map_location="cpu", weights_only=False)
    easp = EASPNetV2(
        vocab_sizes=vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
        num_layers=1, dropout=0.20, max_seq_len=50, bottleneck_dim=24, num_trees=4, tree_depth=3,
        use_tree_head=True, tree_residual_weight=0.5,
    )
    easp.load_state_dict(easp_ckpt["state_dict"])
    tau = float(easp_ckpt.get("best_tau", 0.35))

    ig_idx = _stratified_sample_indices(y_va, n_ig_samples, seed=seed)
    ig_zero = _easp_tabular_and_event_ig(easp, va_t, ig_idx, tau, baseline_tab=None, m_steps=14)
    mean_tab_base = va_t["tabular"].mean(dim=0, keepdim=True)
    ig_mean = _easp_tabular_and_event_ig(easp, va_t, ig_idx, tau, baseline_tab=mean_tab_base, m_steps=14)
    imp_easp = ig_zero["mean_abs_tab_ig"]

    arch_imps = {"lgbm_v3": imp_lgb, "xgb_v3": imp_xgb, "logreg_v3": imp_lr, "easp_v3_ig": imp_easp}
    cross_arch = {}
    pairs = [("lgbm_v3", "xgb_v3"), ("lgbm_v3", "easp_v3_ig"), ("xgb_v3", "easp_v3_ig"), ("lgbm_v3", "logreg_v3")]
    for a, b in pairs:
        cross_arch[f"{a}_vs_{b}"] = _rank_metrics(arch_imps[a], arch_imps[b], feat_cols)

    # 2. Cross-Seed TreeSHAP Stability (Seeds 17, 42, 73 on REES train -> val TreeSHAP)
    tr_raw = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=["target", *feat_cols])
    tr_sub_i = _stratified_sample_indices(tr_raw["target"].to_numpy(dtype=int), 150000, seed=42)
    X_tr_s = tr_raw.iloc[tr_sub_i][feat_cols].to_numpy(dtype=np.float32)
    y_tr_s = tr_raw.iloc[tr_sub_i]["target"].to_numpy(dtype=int)
    X_va_all = va_raw[feat_cols].to_numpy(dtype=np.float32)

    seed_imps = {}
    for sd in (17, 42, 73):
        clf = lgb.LGBMClassifier(
            n_estimators=500, num_leaves=95, learning_rate=0.03, min_child_samples=180,
            subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0,
            metric="None", n_jobs=6, random_state=sd, verbose=-1,
        )
        clf.fit(
            X_tr_s, y_tr_s, eval_set=[(X_va_all, y_va)],
            eval_metric=lambda yt, yp: ("pr_auc", float(average_precision_score(yt, yp)), True),
            callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)],
        )
        sv_sd = _compute_treeshap_matrix(clf, X_shap)
        seed_imps[str(sd)] = np.mean(np.abs(sv_sd), axis=0)

    cross_seed = {
        "seed17_vs_42": _rank_metrics(seed_imps["17"], seed_imps["42"], feat_cols),
        "seed42_vs_73": _rank_metrics(seed_imps["42"], seed_imps["73"], feat_cols),
        "seed17_vs_73": _rank_metrics(seed_imps["17"], seed_imps["73"], feat_cols),
    }

    # 3. Prefix-Stage TreeSHAP Stability (20% vs 40/60/80% on lgbm_v3)
    stage_imps = {}
    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r*100))}%"
        m = np.isclose(ratios_shap, r)
        stage_imps[lbl] = np.mean(np.abs(sv_lgb[m]), axis=0)
    prefix_stability = {
        "20%_vs_40%": _rank_metrics(stage_imps["20%"], stage_imps["40%"], feat_cols),
        "40%_vs_60%": _rank_metrics(stage_imps["40%"], stage_imps["60%"], feat_cols),
        "60%_vs_80%": _rank_metrics(stage_imps["60%"], stage_imps["80%"], feat_cols),
        "20%_vs_80%": _rank_metrics(stage_imps["20%"], stage_imps["80%"], feat_cols),
    }

    # 4. Feature Ablation Attribution Redistribution (full 125 vs without customer history 105)
    groups = partition_v3_features(feat_cols)
    nohist_cols = [c for c in feat_cols if c not in groups["7_customer_history"]]
    nohist_idx = [feat_cols.index(c) for c in nohist_cols]
    clf_nh = lgb.LGBMClassifier(
        n_estimators=500, num_leaves=95, learning_rate=0.03, min_child_samples=180,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.70, reg_alpha=2.0, reg_lambda=8.0,
        metric="None", n_jobs=6, random_state=42, verbose=-1,
    )
    clf_nh.fit(
        X_tr_s[:, nohist_idx], y_tr_s, eval_set=[(X_va_all[:, nohist_idx], y_va)],
        eval_metric=lambda yt, yp: ("pr_auc", float(average_precision_score(yt, yp)), True),
        callbacks=[lgb.early_stopping(40, first_metric_only=True, verbose=False)],
    )
    sv_nh = _compute_treeshap_matrix(clf_nh, X_shap[:, nohist_idx])
    imp_nh = np.mean(np.abs(sv_nh), axis=0)
    ablation_shift = _rank_metrics(imp_lgb[nohist_idx], imp_nh, nohist_cols)

    # 5. Baseline Sensitivity for EASP-Net IG
    baseline_sens = {
        "zero_baseline": {k: v for k, v in ig_zero.items() if k != "mean_abs_tab_ig"},
        "mean_val_baseline": {k: v for k, v in ig_mean.items() if k != "mean_abs_tab_ig"},
        "tabular_ig_zero_vs_mean_val_alignment": _rank_metrics(ig_zero["mean_abs_tab_ig"], ig_mean["mean_abs_tab_ig"], feat_cols),
    }

    top15_lgb = [
        {"feature": feat_cols[i], "mean_abs_shap": round(float(imp_lgb[i]), 6)}
        for i in np.argsort(-imp_lgb)[:15]
    ]

    out = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "causal_disclaimer": "Feature and event attributions reflect model input sensitivity and statistical association, not causal effect.",
        "n_shap_validation_samples": int(len(X_shap)),
        "n_ig_validation_samples": int(len(ig_idx)),
        "top15_lgbm_val_treeshap": top15_lgb,
        "cross_architecture_alignment": cross_arch,
        "cross_seed_treeshap_stability": cross_seed,
        "prefix_stage_shap_stability": prefix_stability,
        "ablation_attribution_shift_wo_history": ablation_shift,
        "easp_ig_baseline_sensitivity": baseline_sens,
    }
    (out_dir / "explainability_stability_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
