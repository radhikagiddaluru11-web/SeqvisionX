"""Phase 13 Step 13.8: Cross-Dataset Explainability Transferability (TreeSHAP + EASP-Net IG)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import kendalltau, spearmanr

from src.evaluation.cross_dataset.cross_domain_trainer import _load_rr_tensors
from src.optimization.optimized_models import EASPNetV2


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
RR_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def _categorize_feature(col: str) -> str:
    if any(k in col for k in ("cart", "v_to_c", "c_to_")):
        return "cart_intent"
    if any(k in col for k in ("u_prior", "u_last", "u_hours", "u_mean")):
        return "user_7d_history"
    if any(k in col for k in ("revisit", "repeat", "cum_freq", "prod_")):
        return "revisit_and_product_focus"
    if any(k in col for k in ("sec", "duration", "dt", "decay", "burst", "dwell", "hour_", "day_", "browsing_freq", "rate")):
        return "temporal_and_cadence"
    return "view_and_session_structure"


def _stratified_sample_indices(y: np.ndarray, n_sample: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if len(y) <= n_sample:
        return np.arange(len(y), dtype=np.int64)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = max(1, min(len(pos), int(round(n_sample * float(y.mean())))))
    n_neg = min(len(neg), n_sample - n_pos)
    idx = np.concatenate([
        rng.choice(pos, size=n_pos, replace=False),
        rng.choice(neg, size=n_neg, replace=False),
    ])
    return np.sort(idx)


def _compute_treeshap_matrix(model: Any, X: np.ndarray) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=np.float64)
    arr = np.asarray(sv, dtype=np.float64)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _rank_summary(shap_vals: np.ndarray, cols: list[str]) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, float]]:
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    total = float(mean_abs.sum()) + 1e-12
    order = np.argsort(-mean_abs)
    top_list = [
        {
            "feature": cols[i],
            "category": _categorize_feature(cols[i]),
            "mean_abs_shap": round(float(mean_abs[i]), 6),
            "share_pct": round(100.0 * float(mean_abs[i]) / total, 3),
            "mean_signed_shap": round(float(mean_signed[i]), 6),
        }
        for i in order[:25]
    ]
    cat_shares: dict[str, float] = {}
    for i, c in enumerate(cols):
        cat = _categorize_feature(c)
        cat_shares[cat] = cat_shares.get(cat, 0.0) + float(mean_abs[i]) / total
    cat_shares = {k: round(100.0 * v, 2) for k, v in sorted(cat_shares.items(), key=lambda kv: -kv[1])}
    return mean_abs, top_list, cat_shares


def _compute_easp_rr_ig(
    ckpt_path: Path,
    rr_proc_dir: Path,
    rr_native_cols: list[str],
    n_ig_samples: int = 300,
    m_steps: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Integrated Gradients attribution on Retailrocket validation sequences for EASPNetV2."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = EASPNetV2(
        vocab_sizes=ckpt["vocab_sizes"],
        tabular_dim=len(rr_native_cols),
        d_model=64,
        hidden_dim=64,
        num_layers=1,
        dropout=0.20,
        max_seq_len=50,
        bottleneck_dim=24,
        num_trees=4,
        tree_depth=3,
        use_tree_head=True,
        tree_residual_weight=0.5,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tau = float(ckpt.get("best_tau", 0.35))

    va_t, _ = _load_rr_tensors("val", rr_proc_dir, rr_native_cols, max_seq_len=50)
    y_va = va_t["target"].numpy().astype(int)
    idx = _stratified_sample_indices(y_va, n_ig_samples, seed=seed)

    view_igs: list[float] = []
    cart_igs: list[float] = []
    last3_shares: list[float] = []
    seq_shares: list[float] = []
    alphas = np.linspace(1.0 / m_steps, 1.0, m_steps, dtype=np.float32)

    for i in idx:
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
        base_tab = torch.zeros_like(tab)

        grad_seq_acc = torch.zeros_like(emb_seq)
        grad_tab_acc = torch.zeros_like(tab)

        # IG in SequenceEventEncoder + tabular input space (mask keeps valid steps)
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

        ig_seq = ((emb_seq - base_seq) * (grad_seq_acc / m_steps)).abs().sum(dim=-1).squeeze(0)[:L].detach().numpy()
        ig_tab = ((tab - base_tab) * (grad_tab_acc / m_steps)).abs().sum().item()

        ev_np = ev.squeeze(0)[:L].numpy()
        for t_i in range(L):
            if ev_np[t_i] == 1:
                view_igs.append(float(ig_seq[t_i]))
            elif ev_np[t_i] == 2:
                cart_igs.append(float(ig_seq[t_i]))
        tot_s = float(ig_seq.sum()) + 1e-12
        last3_shares.append(float(ig_seq[-min(3, L):].sum()) / tot_s)
        seq_shares.append(tot_s / (tot_s + float(ig_tab) + 1e-12))

    mean_v = float(np.mean(view_igs)) if view_igs else 0.0
    mean_c = float(np.mean(cart_igs)) if cart_igs else 0.0
    return {
        "n_ig_validation_samples": int(len(idx)),
        "mean_abs_ig_per_view_event": round(mean_v, 6),
        "mean_abs_ig_per_cart_event": round(mean_c, 6),
        "cart_to_view_event_ig_ratio": round(mean_c / max(mean_v, 1e-9), 3),
        "last3_steps_seq_ig_share_pct": round(100.0 * float(np.mean(last3_shares)), 2),
        "sequence_vs_total_ig_share_pct": round(100.0 * float(np.mean(seq_shares)), 2),
        "tabular_vs_total_ig_share_pct": round(100.0 * (1.0 - float(np.mean(seq_shares))), 2),
    }


def run_explainability_transfer(
    rees_v3_dir: Path = REES_V3_DIR,
    rr_proc_dir: Path = RR_PROC_DIR,
    ckpt_dir: Path = RR_CKPT_DIR,
    out_dir: Path = CROSS_OUT_DIR,
    n_shap_samples: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare TreeSHAP & EASP-Net IG strictly on validation splits (zero test leakage)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = json.loads((rr_proc_dir / "rr_feature_schema.json").read_text(encoding="utf-8"))
    common_cols: list[str] = schema["common_cols"]
    rr_native_cols: list[str] = schema["rr_native_cols"]

    # Validation splits ONLY for explainability audit hygiene
    rees_val = pd.read_parquet(rees_v3_dir / "val_features_v3.parquet", columns=["target", "completion_ratio", *common_cols])
    rr_val = pd.read_parquet(rr_proc_dir / "val_rr_features.parquet", columns=["target", "completion_ratio", *rr_native_cols])

    idx_rees = _stratified_sample_indices(rees_val["target"].to_numpy(dtype=int), n_shap_samples, seed=seed)
    idx_rr = _stratified_sample_indices(rr_val["target"].to_numpy(dtype=int), n_shap_samples, seed=seed)

    rees_sub = rees_val.iloc[idx_rees].reset_index(drop=True)
    rr_sub = rr_val.iloc[idx_rr].reset_index(drop=True)

    lgb_rees = joblib.load(ckpt_dir / "b1_rees_common83_lgbm.joblib")
    lgb_rr_c = joblib.load(ckpt_dir / "b1_rr_common83_lgbm.joblib")
    lgb_rr_nat = joblib.load(ckpt_dir / "rr_lgbm_v3.joblib")

    sv_rees = _compute_treeshap_matrix(lgb_rees, rees_sub[common_cols].to_numpy(dtype=np.float32))
    sv_rr_c = _compute_treeshap_matrix(lgb_rr_c, rr_sub[common_cols].to_numpy(dtype=np.float32))
    sv_rr_nat_full = _compute_treeshap_matrix(lgb_rr_nat, rr_sub[rr_native_cols].to_numpy(dtype=np.float32))

    # Project native RR SHAP onto same common_cols for direct subspace comparison
    nat_col_idx = [rr_native_cols.index(c) for c in common_cols]
    sv_rr_nat_common = sv_rr_nat_full[:, nat_col_idx]

    imp_rees, top_rees, cats_rees = _rank_summary(sv_rees, common_cols)
    imp_rr_c, top_rr_c, cats_rr_c = _rank_summary(sv_rr_c, common_cols)
    imp_rr_nat_c, _, _ = _rank_summary(sv_rr_nat_common, common_cols)
    _, top_rr_nat, cats_rr_nat = _rank_summary(sv_rr_nat_full, rr_native_cols)

    rho_c, p_rho_c = spearmanr(imp_rees, imp_rr_c)
    tau_c, p_tau_c = kendalltau(imp_rees, imp_rr_c)
    rho_nat, _ = spearmanr(imp_rees, imp_rr_nat_c)

    top5_rees = {d["feature"] for d in top_rees[:5]}
    top10_rees = {d["feature"] for d in top_rees[:10]}
    top20_rees = {d["feature"] for d in top_rees[:20]}
    top5_rr = {d["feature"] for d in top_rr_c[:5]}
    top10_rr = {d["feature"] for d in top_rr_c[:10]}
    top20_rr = {d["feature"] for d in top_rr_c[:20]}

    # Stage-by-stage (20/40/60/80%) Spearman rank stability on common 83 features
    stage_stability: dict[str, Any] = {}
    r_rees = rees_sub["completion_ratio"].to_numpy(dtype=float)
    r_rr = rr_sub["completion_ratio"].to_numpy(dtype=float)
    for r in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(r * 100))}%"
        mr = np.isclose(r_rees, r)
        mc = np.isclose(r_rr, r)
        ir = np.mean(np.abs(sv_rees[mr]), axis=0)
        ic = np.mean(np.abs(sv_rr_c[mc]), axis=0)
        s_rho, _ = spearmanr(ir, ic)
        t10_r = {common_cols[i] for i in np.argsort(-ir)[:10]}
        t10_c = {common_cols[i] for i in np.argsort(-ic)[:10]}
        stage_stability[lbl] = {
            "spearman_rho": round(float(s_rho), 5),
            "top10_overlap_count": len(t10_r & t10_c),
            "rees_top5": [common_cols[i] for i in np.argsort(-ir)[:5]],
            "rr_top5": [common_cols[i] for i in np.argsort(-ic)[:5]],
        }

    easp_rr_ig = _compute_easp_rr_ig(ckpt_dir / "rr_easp_net_v3.pt", rr_proc_dir, rr_native_cols, n_ig_samples=250, seed=seed)

    # Read REES46 Phase 10 global explanation reference if present
    rees_p10_ref = {}
    p10_g_path = PROJECT_ROOT / "results" / "explainability" / "phase10" / "phase10_global_explanations.json"
    if p10_g_path.exists():
        p10_g = json.loads(p10_g_path.read_text(encoding="utf-8"))
        rees_p10_ref["easp_v3_split_half_spearman"] = p10_g.get("easp_v3", {}).get("split_half_spearman_rho")
        rees_p10_ref["stack_oof_lr_top5"] = [d["feature"] for d in p10_g.get("stack_oof_lr", {}).get("top20_features", [])[:5]]

    report = {
        "audit_scope": "validation_splits_only_zero_test_access",
        "n_shap_samples_per_dataset": {"rees46_val": int(len(rees_sub)), "retailrocket_val": int(len(rr_sub))},
        "common_83_treeshap_rank_alignment": {
            "spearman_rho": round(float(rho_c), 5),
            "spearman_pvalue": float(p_rho_c),
            "kendall_tau": round(float(tau_c), 5),
            "kendall_pvalue": float(p_tau_c),
            "spearman_rho_vs_rr_native_projected": round(float(rho_nat), 5),
            "top5_overlap_count": len(top5_rees & top5_rr),
            "top5_overlap_features": sorted(top5_rees & top5_rr),
            "top10_overlap_count": len(top10_rees & top10_rr),
            "top10_overlap_features": sorted(top10_rees & top10_rr),
            "top20_overlap_count": len(top20_rees & top20_rr),
        },
        "category_attribution_shares_pct": {
            "rees46_common83_lgbm": cats_rees,
            "retailrocket_common83_lgbm": cats_rr_c,
            "retailrocket_native101_lgbm": cats_rr_nat,
        },
        "rees46_common83_top25": top_rees,
        "retailrocket_common83_top25": top_rr_c,
        "retailrocket_native101_top25": top_rr_nat,
        "stage_by_stage_stability": stage_stability,
        "retailrocket_easp_net_integrated_gradients": easp_rr_ig,
        "rees46_phase10_reference": rees_p10_ref,
    }
    (out_dir / "explainability_transfer_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
