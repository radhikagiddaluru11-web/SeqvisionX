"""Phase 15 Section 10: Consolidated Explainability Across Merchants, Joint Training & Catalogue Adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, spearmanr

from src.evaluation.cross_dataset.explainability_transfer import (
    _compute_treeshap_matrix,
    _rank_summary,
    _stratified_sample_indices,
)
from src.models.domain_invariant.catalogue_adapter import ALL_CATALOGUE_COLS, OptionalCatalogueAdapter
from src.models.domain_invariant.domain_invariant_model import DomainInvariantEASPNet
from src.models.domain_invariant.domain_trainer import load_domain_tensors
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
REES_SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
RR_PROC_DIR = PROJECT_ROOT / "datasets" / "external" / "retailrocket_processed"
P15_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
P15_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase15"


def _compute_di_easp_ig_with_catalogue(
    ckpt_path: Path,
    va_t: dict[str, torch.Tensor],
    sample_idx: np.ndarray,
    use_mean_baseline: bool = False,
    m_steps: int = 14,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mod = DomainInvariantEASPNet(
        behav_dim=int(ckpt.get("behav_dim", 83)),
        cat_dim=int(ckpt.get("cat_dim", 42)),
        d_model=64, hidden_dim=64, dropout=0.20, max_seq_len=50,
        bottleneck_dim=24, num_trees=4, tree_depth=3, use_catalogue_adapter=True,
    )
    mod.load_state_dict(ckpt["state_dict"])
    mod.eval()
    tau = float(ckpt.get("tau", 0.35))
    alphas = np.linspace(1.0 / m_steps, 1.0, m_steps, dtype=np.float32)

    base_btab = va_t["behav_tabular"].mean(dim=0, keepdim=True) if use_mean_baseline else None
    base_ctab = va_t["cat_tabular"].mean(dim=0, keepdim=True) if use_mean_baseline else None

    seq_shares, behav_shares, cat_shares, cat_gates = [], [], [], []
    behav_ig_mat = []

    for i in sample_idx:
        ev = va_t["event_ids"][i : i + 1]
        cseq = va_t["cont_seq_feats"][i : i + 1]
        mask = va_t["mask"][i : i + 1]
        btab = va_t["behav_tabular"][i : i + 1]
        ctab = va_t["cat_tabular"][i : i + 1]
        cav = va_t["cat_avail_flags"][i : i + 1]
        plen = va_t["prefix_len"][i : i + 1]

        with torch.no_grad():
            emb_seq = mod.seq_encoder(ev, cseq)
        b_s = torch.zeros_like(emb_seq)
        b_b = torch.zeros_like(btab) if base_btab is None else base_btab.clone()
        b_c = torch.zeros_like(ctab) if base_ctab is None else base_ctab.clone()

        gs_acc = torch.zeros_like(emb_seq)
        gb_acc = torch.zeros_like(btab)
        gc_acc = torch.zeros_like(ctab)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()

        for a in alphas:
            xs = (b_s + float(a) * (emb_seq - b_s)).detach().requires_grad_(True)
            xb = (b_b + float(a) * (btab - b_b)).detach().requires_grad_(True)
            xc = (b_c + float(a) * (ctab - b_c)).detach().requires_grad_(True)

            packed = torch.nn.utils.rnn.pack_padded_sequence(xs, lengths, batch_first=True, enforce_sorted=False)
            out_p, _ = mod.rnn(packed)
            h, _ = torch.nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=xs.size(1))
            attn_pool, _ = mod.attn(h, mask)
            l_idx = (mask.sum(dim=1).clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
            last_h = h.gather(dim=1, index=l_idx).squeeze(1)
            h_seq = mod.seq_proj(torch.cat([attn_pool, last_h], dim=-1))
            h_tab = mod.tab_norm(mod.tab_skip(xb) + mod.tab_mlp(xb))
            norm_len = (torch.log1p(plen) / np.log1p(mod.max_seq_len)).unsqueeze(-1)
            g_seq = mod.fusion_gate(torch.cat([h_seq, h_tab, norm_len], dim=-1))
            u_behav = g_seq * h_seq + (1.0 - g_seq) * h_tab
            cat_res, g_cat = mod.cat_adapter(xc, cav, u_behav)
            u = u_behav + cat_res
            skip_logit = mod.direct_linear(torch.cat([u, xb], dim=-1)).squeeze(-1)
            c = mod.bottleneck(u)
            tree_out = mod.tree_head(c, tau=tau)
            logits = skip_logit + 0.5 * tree_out["logits"]

            gs, gb, gc = torch.autograd.grad(logits.sum(), [xs, xb, xc])
            gs_acc += gs
            gb_acc += gb
            gc_acc += gc

        ig_s = float(((emb_seq - b_s) * (gs_acc / m_steps)).abs().sum().item())
        ig_b_vec = ((btab - b_b) * (gb_acc / m_steps)).abs().squeeze(0).detach().numpy()
        ig_b = float(ig_b_vec.sum())
        ig_c = float(((ctab - b_c) * (gc_acc / m_steps)).abs().sum().item())
        tot = ig_s + ig_b + ig_c + 1e-12
        seq_shares.append(ig_s / tot)
        behav_shares.append(ig_b / tot)
        cat_shares.append(ig_c / tot)
        cat_gates.append(float(g_cat.abs().mean().item()))
        behav_ig_mat.append(ig_b_vec)

    return {
        "n_samples": int(len(sample_idx)),
        "mean_seq_ig_share_pct": round(100.0 * float(np.mean(seq_shares)), 2),
        "mean_behav_83_ig_share_pct": round(100.0 * float(np.mean(behav_shares)), 2),
        "mean_catalogue_ig_share_pct": round(100.0 * float(np.mean(cat_shares)), 2),
        "mean_catalogue_gate_activation": round(float(np.mean(cat_gates)), 4),
        "_behav_ig_mean": np.mean(np.vstack(behav_ig_mat), axis=0),
    }


def run_explainability_evaluation(
    ckpt_dir: Path = P15_CKPT_DIR,
    out_dir: Path = P15_OUT_DIR,
    n_shap: int = 2500,
    seed: int = 42,
) -> dict[str, Any]:
    """Explain Independent, Joint & Catalogue-Adapter canonical models strictly on validation sets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== PHASE 15 SECTION 10: EXPLAINABILITY ACROSS MERCHANTS & ADAPTER (VAL ONLY) ===", flush=True)

    canon_cols = list(CANONICAL_83_COLS)
    all_cat_cols = list(ALL_CATALOGUE_COLS)
    rees_va = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", "completion_ratio", *canon_cols, *all_cat_cols])
    rr_va = pd.read_parquet(RR_PROC_DIR / "val_rr_features.parquet", columns=["target", "completion_ratio", *canon_cols])

    idx_r = _stratified_sample_indices(rees_va["target"].to_numpy(dtype=int), n_shap, seed=seed)
    idx_rr = _stratified_sample_indices(rr_va["target"].to_numpy(dtype=int), n_shap, seed=seed)

    X_r = rees_va.iloc[idx_r][canon_cols].to_numpy(dtype=np.float32)
    X_rr = rr_va.iloc[idx_rr][canon_cols].to_numpy(dtype=np.float32)

    lgb_r = joblib.load(ckpt_dir / "rees_di_lgbm.joblib")
    lgb_rr = joblib.load(ckpt_dir / "rr_di_lgbm.joblib")
    lgb_j = joblib.load(ckpt_dir / "joint_di_lgbm.joblib")

    sv_r_ind = _compute_treeshap_matrix(lgb_r, X_r)
    sv_rr_ind = _compute_treeshap_matrix(lgb_rr, X_rr)
    sv_j_r = _compute_treeshap_matrix(lgb_j, X_r)
    sv_j_rr = _compute_treeshap_matrix(lgb_j, X_rr)

    imp_r_ind, top_r_ind, cats_r_ind = _rank_summary(sv_r_ind, canon_cols)
    imp_rr_ind, top_rr_ind, cats_rr_ind = _rank_summary(sv_rr_ind, canon_cols)
    imp_j_r, top_j_r, cats_j_r = _rank_summary(sv_j_r, canon_cols)
    imp_j_rr, top_j_rr, cats_j_rr = _rank_summary(sv_j_rr, canon_cols)

    def _align(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        rho, pr = spearmanr(a, b)
        tau, _ = kendalltau(a, b)
        t5a = {canon_cols[i] for i in np.argsort(-a)[:5]}
        t5b = {canon_cols[i] for i in np.argsort(-b)[:5]}
        t10a = {canon_cols[i] for i in np.argsort(-a)[:10]}
        t10b = {canon_cols[i] for i in np.argsort(-b)[:10]}
        return {
            "spearman_rho": round(float(rho), 5),
            "spearman_pvalue": float(pr),
            "kendall_tau": round(float(tau), 5),
            "top5_overlap": len(t5a & t5b),
            "top10_overlap": len(t10a & t10b),
            "top10_overlap_features": sorted(t10a & t10b),
        }

    # Prefix-stage attribution alignment on joint_di_lgbm (20/40/60/80%)
    rat_r = rees_va.iloc[idx_r]["completion_ratio"].to_numpy(dtype=float)
    stage_align = {}
    for rv in (0.2, 0.4, 0.6, 0.8):
        lbl = f"{int(round(rv*100))}%"
        m_r = np.isclose(rat_r, rv)
        rat_rr = rr_va.iloc[idx_rr]["completion_ratio"].to_numpy(dtype=float)
        m_rr = np.isclose(rat_rr, rv)
        stage_align[lbl] = _align(np.mean(np.abs(sv_j_r[m_r]), axis=0), np.mean(np.abs(sv_j_rr[m_rr]), axis=0))

    # Integrated Gradients Catalogue vs Behavioural Stream & Baseline Sensitivity
    ad_r = joblib.load(ckpt_dir / "rees_canonical83_adapter.joblib")
    rees_tr = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=all_cat_cols)
    cat_ad = OptionalCatalogueAdapter().fit(rees_tr)
    del rees_tr
    C_va_sc, Av_va = cat_ad.transform(rees_va, mode="full_catalogue", scaled=True)
    va_t_cat = load_domain_tensors(
        REES_SEQ_DIR / "val_prefixes.parquet", rees_va, ad_r.transform_scaled(rees_va), C_va_sc, Av_va
    )
    ig_idx = _stratified_sample_indices(rees_va["target"].to_numpy(dtype=int), 160, seed=seed)
    ig_zero = _compute_di_easp_ig_with_catalogue(ckpt_dir / "rees_di_easp_catalogue_adapter.pt", va_t_cat, ig_idx, use_mean_baseline=False)
    ig_mean = _compute_di_easp_ig_with_catalogue(ckpt_dir / "rees_di_easp_catalogue_adapter.pt", va_t_cat, ig_idx, use_mean_baseline=True)
    ig_base_rho, _ = spearmanr(ig_zero["_behav_ig_mean"], ig_mean["_behav_ig_mean"])

    # Also evaluate IG when catalogue is deliberately unavailable (verify cat share drops strictly to 0.0%)
    va_t_nocat = {**va_t_cat, "cat_tabular": torch.zeros_like(va_t_cat["cat_tabular"]), "cat_avail_flags": torch.zeros_like(va_t_cat["cat_avail_flags"])}
    ig_nocat = _compute_di_easp_ig_with_catalogue(ckpt_dir / "rees_di_easp_catalogue_adapter.pt", va_t_nocat, ig_idx[:60], use_mean_baseline=False)

    # Local explanations on joint_di_lgbm (2 representative validation cases)
    local_cases = []
    probs_j_r = lgb_j.predict_proba(X_r)[:, 1]
    for kind, row_i in [("high_intent_val_case", int(np.argmax(probs_j_r))), ("low_intent_val_case", int(np.argmin(probs_j_r)))]:
        sv_row = sv_j_r[row_i]
        pos_i = np.argsort(-sv_row)[:5]
        neg_i = np.argsort(sv_row)[:5]
        local_cases.append({
            "case": kind,
            "predicted_prob": round(float(probs_j_r[row_i]), 5),
            "true_label": int(rees_va.iloc[idx_r[row_i]]["target"]),
            "top_positive_contributors": [{"feature": canon_cols[j], "value": round(float(X_r[row_i, j]), 4), "shap": round(float(sv_row[j]), 5)} for j in pos_i],
            "top_negative_contributors": [{"feature": canon_cols[j], "value": round(float(X_r[row_i, j]), 4), "shap": round(float(sv_row[j]), 5)} for j in neg_i],
        })

    out = {
        "evaluation_scope": "validation_splits_only_zero_test_access",
        "causal_disclaimer": "Feature and catalogue attributions reflect model input sensitivity and statistical association, not causal effect.",
        "cross_merchant_treeshap_alignment": {
            "indep_rees_vs_indep_rr": _align(imp_r_ind, imp_rr_ind),
            "joint_on_rees_vs_joint_on_rr": _align(imp_j_r, imp_j_rr),
            "indep_rees_vs_joint_on_rees": _align(imp_r_ind, imp_j_r),
            "indep_rr_vs_joint_on_rr": _align(imp_rr_ind, imp_j_rr),
        },
        "prefix_stage_joint_alignment": stage_align,
        "category_attribution_shares_pct": {
            "indep_rees_83": cats_r_ind,
            "indep_rr_83": cats_rr_ind,
            "joint_on_rees_83": cats_j_r,
            "joint_on_rr_83": cats_j_rr,
        },
        "top15_joint_on_rees": top_j_r[:15],
        "top15_joint_on_rr": top_j_rr[:15],
        "catalogue_adapter_ig_attribution": {
            "zero_baseline": {k: v for k, v in ig_zero.items() if not k.startswith("_")},
            "mean_val_baseline": {k: v for k, v in ig_mean.items() if not k.startswith("_")},
            "catalogue_unavailable_fallback": {k: v for k, v in ig_nocat.items() if not k.startswith("_")},
            "baseline_sensitivity_behav_spearman": round(float(ig_base_rho), 5),
        },
        "local_prediction_examples": local_cases,
    }
    (out_dir / "explainability_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
