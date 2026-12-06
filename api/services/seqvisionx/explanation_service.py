"""Phase 16 Explainable AI Service (TreeSHAP + Gauss-Legendre IG + Stacker Unrolling)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import shap
import torch
from scipy.special import expit, logit

from api.schemas.seqvisionx.prediction import EventInput
from api.services.seqvisionx.calibration_service import calibration_service
from api.services.seqvisionx.inference_service import (
    _build_5stream_tensors,
    _build_di_tensors,
    _events_to_prefix_df_and_seq,
    _load_prepared_slice,
)
from api.services.seqvisionx.model_registry import SchemaIncompatibleError, phase16_registry
from src.explainability.shap_explainer import EXPLANATION_LIMITATION_NOTE


class ExplainabilityUnsupportedError(ValueError):
    """Raised when a requested model has no verified compatible explainer."""


NON_CAUSAL_DISCLAIMER = (
    "These feature and event attributions describe local statistical model sensitivity along "
    "the reference baseline path or TreeSHAP interventional expectation; they do NOT establish causal effects "
    f"({EXPLANATION_LIMITATION_NOTE})"
)

LOCAL_VS_GLOBAL_DISTINCTION = (
    "local_attributions measure how specific observed feature values for THIS individual prefix shift its "
    "own prediction away from the baseline, whereas global_feature_importance summarizes the model's average "
    "split-gain/weight magnitude across the whole training population."
)

_TREE_EXPLAINER_CACHE: dict[int, shap.TreeExplainer] = {}


def _get_tree_explainer(model_obj: Any) -> shap.TreeExplainer:
    key = id(model_obj)
    if key not in _TREE_EXPLAINER_CACHE:
        _TREE_EXPLAINER_CACHE[key] = shap.TreeExplainer(model_obj)
    return _TREE_EXPLAINER_CACHE[key]


def _scalar_expected_value(ev: Any) -> float:
    arr = np.asarray(ev, dtype=np.float64).ravel()
    return float(arr[1] if len(arr) >= 2 else arr[0])


def _tree_shap_margin_row(tree_model: Any, x_row: np.ndarray) -> tuple[np.ndarray, float]:
    ex = _get_tree_explainer(tree_model)
    sv = ex.shap_values(x_row.reshape(1, -1))
    if isinstance(sv, list):
        arr = np.asarray(sv[1], dtype=np.float64).ravel()
    else:
        a = np.asarray(sv, dtype=np.float64)
        arr = a[0, :, 1] if (a.ndim == 3 and a.shape[-1] == 2) else a.ravel()
    return arr, _scalar_expected_value(ex.expected_value)


def _global_importance_items(model_obj: Any, feature_names: list[str], top_k: int) -> list[dict[str, Any]]:
    if hasattr(model_obj, "feature_importances_"):
        imp = np.asarray(model_obj.feature_importances_, dtype=np.float64)
    elif hasattr(model_obj, "booster_"):
        imp = np.asarray(model_obj.booster_.feature_importance(importance_type="gain"), dtype=np.float64)
    elif hasattr(model_obj, "coef_"):
        imp = np.abs(np.asarray(model_obj.coef_, dtype=np.float64).ravel())
    else:
        return []

    tot = float(imp.sum())
    if tot <= 0.0:
        return []
    norm = imp / tot
    order = np.argsort(norm)[::-1][:top_k]
    return [
        {"feature": feature_names[int(j)], "value": 0.0, "attribution": round(float(norm[int(j)]), 6)}
        for j in order
    ]


def _di_easp_ig_row(
    mod: Any,
    tau: float,
    dt: dict[str, torch.Tensor],
    m_steps: int = 20,
) -> dict[str, Any]:
    """Exact Gauss-Legendre Integrated Gradients in logit space for DomainInvariantEASPNet."""
    ev = dt["event_ids"][0:1]
    cseq = dt["cont_seq_feats"][0:1]
    mask = dt["mask"][0:1]
    btab = dt["behav_tabular"][0:1]
    plen = dt["prefix_len"][0:1]
    ctab = dt["cat_tabular"][0:1]
    cav = dt["cat_avail_flags"][0:1]

    with torch.no_grad():
        emb_seq = mod.seq_encoder(ev, cseq)
        out_orig = mod(ev, cseq, mask, btab, plen, ctab, cav, tau=tau)
        f_x = float(out_orig["logits"].item())
        alpha = out_orig["alpha"].squeeze(0).detach().numpy()

    b_s = torch.zeros_like(emb_seq)
    b_b = torch.zeros_like(btab)
    b_c = torch.zeros_like(ctab)

    nodes_gl, weights_gl = np.polynomial.legendre.leggauss(m_steps)
    alphas = 0.5 * (nodes_gl + 1.0)
    w_gl = 0.5 * weights_gl

    # Compute exact baseline output at (b_s, b_b, b_c)
    def _forward_emb(xs: torch.Tensor, xb: torch.Tensor, xc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = torch.nn.utils.rnn.pack_padded_sequence(xs, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = mod.rnn(packed)
        h, _ = torch.nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=xs.size(1))
        attn_pool, _ = mod.attn(h, mask)
        l_idx = (mask.sum(dim=1).clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        last_h = h.gather(dim=1, index=l_idx).squeeze(1)
        h_seq = mod.seq_proj(torch.cat([attn_pool, last_h], dim=-1))
        h_tab = mod.tab_norm(mod.tab_skip(xb) + mod.tab_mlp(xb))
        norm_len = (torch.log1p(plen) / math.log1p(mod.max_seq_len)).unsqueeze(-1)
        g_seq = mod.fusion_gate(torch.cat([h_seq, h_tab, norm_len], dim=-1))
        u_behav = g_seq * h_seq + (1.0 - g_seq) * h_tab
        if mod.use_catalogue_adapter:
            cat_res, _ = mod.cat_adapter(xc, cav, u_behav)
        else:
            cat_res = torch.zeros_like(u_behav)
        u = u_behav + cat_res
        skip_logit = mod.direct_linear(torch.cat([u, xb], dim=-1)).squeeze(-1)
        c = mod.bottleneck(u)
        t_out = mod.tree_head(c, tau=tau)
        return skip_logit + 0.5 * t_out["logits"], h_tab

    with torch.no_grad():
        f_base = float(_forward_emb(b_s, b_b, b_c)[0].item())

    gs_acc = torch.zeros_like(emb_seq)
    gb_acc = torch.zeros_like(btab)
    gc_acc = torch.zeros_like(ctab)
    for a, w in zip(alphas, w_gl):
        xs = (b_s + float(a) * (emb_seq - b_s)).detach().requires_grad_(True)
        xb = (b_b + float(a) * (btab - b_b)).detach().requires_grad_(True)
        xc = (b_c + float(a) * (ctab - b_c)).detach().requires_grad_(True)
        lg, _ = _forward_emb(xs, xb, xc)
        gs, gb, gc = torch.autograd.grad(lg.sum(), [xs, xb, xc], allow_unused=True)
        if gs is not None:
            gs_acc += float(w) * gs
        if gb is not None:
            gb_acc += float(w) * gb
        if gc is not None:
            gc_acc += float(w) * gc

    attr_s = ((emb_seq - b_s) * gs_acc).squeeze(0).detach().numpy()
    attr_b = ((btab - b_b) * gb_acc).squeeze(0).detach().numpy().astype(np.float64)
    attr_c = ((ctab - b_c) * gc_acc).squeeze(0).detach().numpy().astype(np.float64)

    total_attr = float(attr_s.sum() + attr_b.sum() + (attr_c.sum() if mod.use_catalogue_adapter else 0.0))
    comp_err = abs((f_x - f_base) - total_attr)
    ev_scores = attr_s.sum(axis=-1)
    k_obs = int(mask[0].sum().item())
    return {
        "f_x": f_x,
        "f_base": f_base,
        "tab_attr": attr_b,
        "seq_total": float(attr_s.sum()),
        "cat_total": float(attr_c.sum()) if mod.use_catalogue_adapter else 0.0,
        "event_scores": [float(ev_scores[j]) for j in range(k_obs)],
        "attention_weights": [float(alpha[j]) for j in range(k_obs)],
        "completeness_error": float(comp_err),
    }


def _v3_easp_ig_row(
    mod: Any,
    tau: float,
    st: dict[str, torch.Tensor],
    m_steps: int = 20,
) -> dict[str, Any]:
    """Exact Gauss-Legendre IG in logit space for EASPNetV2 (REES46 v3 / Retailrocket v3)."""
    ev = st["event_ids"][0:1]
    c1 = st["cat1_ids"][0:1]
    c2 = st["cat2_ids"][0:1]
    br = st["brand_ids"][0:1]
    cont = st["cont_feats"][0:1]
    mask = st["mask"][0:1]
    tab = st["tabular"][0:1]
    plen = st["prefix_len"][0:1]

    with torch.no_grad():
        emb_seq = mod.seq_encoder(ev, c1, c2, br, cont)
        out_orig = mod(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
        f_x = float(out_orig["logits"].item())
        alpha = out_orig["alpha"].squeeze(0).detach().numpy()

    b_s = torch.zeros_like(emb_seq)
    b_t = torch.zeros_like(tab)

    def _forward_emb(xs: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = torch.nn.utils.rnn.pack_padded_sequence(xs, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = mod.rnn(packed)
        h, _ = torch.nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=xs.size(1))
        attn_pool, _ = mod.attn(h, mask)
        l_idx = (mask.sum(dim=1).clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        last_h = h.gather(dim=1, index=l_idx).squeeze(1)
        h_seq = mod.seq_proj(torch.cat([attn_pool, last_h], dim=-1))
        h_tab = mod.tab_norm(mod.tab_skip(xb) + mod.tab_mlp(xb))
        norm_len = (torch.log1p(plen) / math.log1p(mod.max_seq_len)).unsqueeze(-1)
        g_seq = mod.gate_net(torch.cat([h_seq, h_tab, norm_len], dim=-1))
        u = g_seq * h_seq + (1.0 - g_seq) * h_tab
        skip_logit = mod.direct_linear(torch.cat([u, xb], dim=-1)).squeeze(-1)
        c = mod.bottleneck(u)
        t_out = mod.tree_head(c, tau=tau)
        return skip_logit + float(getattr(mod, "tree_residual_weight", 0.5)) * t_out["logits"]

    with torch.no_grad():
        f_base = float(_forward_emb(b_s, b_t).item())

    nodes_gl, weights_gl = np.polynomial.legendre.leggauss(m_steps)
    alphas = 0.5 * (nodes_gl + 1.0)
    w_gl = 0.5 * weights_gl
    gs_acc = torch.zeros_like(emb_seq)
    gt_acc = torch.zeros_like(tab)

    for a, w in zip(alphas, w_gl):
        xs = (b_s + float(a) * (emb_seq - b_s)).detach().requires_grad_(True)
        xb = (b_t + float(a) * (tab - b_t)).detach().requires_grad_(True)
        lg = _forward_emb(xs, xb)
        gs, gt = torch.autograd.grad(lg.sum(), [xs, xb])
        gs_acc += float(w) * gs
        gt_acc += float(w) * gt

    attr_s = ((emb_seq - b_s) * gs_acc).squeeze(0).detach().numpy()
    attr_t = ((tab - b_t) * gt_acc).squeeze(0).detach().numpy().astype(np.float64)
    comp_err = abs((f_x - f_base) - float(attr_s.sum() + attr_t.sum()))
    ev_scores = attr_s.sum(axis=-1)
    k_obs = int(mask[0].sum().item())
    return {
        "f_x": f_x,
        "f_base": f_base,
        "tab_attr": attr_t,
        "seq_total": float(attr_s.sum()),
        "event_scores": [float(ev_scores[j]) for j in range(k_obs)],
        "attention_weights": [float(alpha[j]) for j in range(k_obs)],
        "completeness_error": float(comp_err),
    }


def _format_top_pos_neg(x_vals: np.ndarray, attr_vals: np.ndarray, names: list[str], top_k: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs = [
        {"feature": names[i], "value": round(float(x_vals[i]), 4), "attribution": round(float(attr_vals[i]), 6)}
        for i in range(len(names))
    ]
    pos = sorted([p for p in pairs if p["attribution"] > 0], key=lambda d: d["attribution"], reverse=True)[:top_k]
    neg = sorted([p for p in pairs if p["attribution"] < 0], key=lambda d: d["attribution"])[:top_k]
    return pos, neg


def run_local_explanation(
    request_id: str,
    model_id: str,
    dataset_id: str | None = None,
    session_id: str | None = None,
    events: list[EventInput] | None = None,
    prefix_stage: int | None = None,
    merchant_domain: str | None = None,
    calibration_method: str = "platt",
    top_k: int = 6,
    ig_steps: int = 20,
) -> dict[str, Any]:
    spec = phase16_registry.get_spec(model_id)
    if not spec.explainability_support.get("supported", False):
        raise ExplainabilityUnsupportedError(
            f"Model '{model_id}' lacks a verified compatible explainer: {spec.explainability_support.get('reason', 'unsupported')}."
        )

    bundle = phase16_registry.get_loaded_model(model_id)
    if events is not None:
        df_f, df_s = _events_to_prefix_df_and_seq(events, session_id or "inline_session_1", prefix_stage)
    elif dataset_id is not None:
        df_f, df_s = _load_prepared_slice(dataset_id, [session_id] if session_id else None, prefix_stage, max_rows=1)
    else:
        raise ValueError("Provide either 'dataset_id' or inline 'events'.")

    ok, missing = phase16_registry.validate_feature_columns(model_id, df_f.columns)
    if not ok:
        raise SchemaIncompatibleError(f"Missing required features for '{model_id}': {missing[:5]}")

    cols = spec.required_features
    X_raw = df_f.iloc[:1][cols].to_numpy(dtype=np.float32)
    plen = np.array(
        [float(df_f["prefix_len"].iloc[0] if "prefix_len" in df_f.columns else df_f["n_events_prefix"].iloc[0])],
        dtype=np.float32,
    )
    sid_out = str(df_f["session_id"].iloc[0])
    stage_out = int(df_f["prefix_stage"].iloc[0]) if "prefix_stage" in df_f.columns and df_f["prefix_stage"].iloc[0] in (20, 40, 60, 80) else prefix_stage

    warnings: list[str] = []
    ev_attr_out: list[dict[str, Any]] | None = None
    completeness_err: float | None = None
    baseline_cfg: dict[str, Any]
    exp_method: str
    attr_vec = np.zeros(len(cols), dtype=np.float64)
    p_raw_val = 0.5
    global_imp: list[dict[str, Any]] = []

    if spec.model_family.startswith("domain_invariant"):
        adapter = bundle.get("adapter")
        X_sc = adapter.transform_scaled(df_f.iloc[:1]) if adapter is not None else X_raw

        if model_id in ("di_lgbm_83", "rr_di_lgbm_83", "joint_di_lgbm_83"):
            lgb_m = bundle["lgbm"]
            p_raw_val = float(lgb_m.predict_proba(X_raw)[0, 1])
            attr_vec, phi0 = _tree_shap_margin_row(lgb_m, X_raw[0])
            f_x = float(logit(np.clip(p_raw_val, 1e-6, 1.0 - 1e-6)))
            completeness_err = round(abs((f_x - phi0) - float(attr_vec.sum())), 6)
            exp_method = "TreeSHAP (exact margin/logit space)"
            baseline_cfg = {"tree_shap_baseline": "empirical_training_tree_path_expectation", "expected_margin": round(phi0, 6)}
            global_imp = _global_importance_items(lgb_m, cols, top_k)

        elif model_id in ("di_easp_net_83", "rees_di_easp_catalogue_adapter"):
            dt = _build_di_tensors(df_s.iloc[:1] if df_s is not None else None, df_f.iloc[:1], X_sc, plen)
            ig = _di_easp_ig_row(bundle["easp"], float(bundle["tau"]), dt, m_steps=ig_steps)
            p_raw_val = float(expit(ig["f_x"]))
            attr_vec = ig["tab_attr"]
            completeness_err = round(ig["completeness_error"], 6)
            exp_method = f"Gauss-Legendre Integrated Gradients (m={ig_steps}, logit space)"
            baseline_cfg = {"tabular_baseline": "zero_scaled_median_reference", "sequence_baseline": "zero_embedding", "f_base_logit": round(ig["f_base"], 6)}
            seq_evs = df_s.iloc[0]["seq_event_ids"] if df_s is not None else [1]
            ev_attr_out = [
                {
                    "step": idx,
                    "event_type": "view" if int(seq_evs[idx]) == 1 else "cart",
                    "attribution_score": round(float(ig["event_scores"][idx]), 6),
                    "attention_weight": round(float(ig["attention_weights"][idx]), 6),
                }
                for idx in range(len(ig["event_scores"]))
            ]
            global_imp = [{"feature": "sequence_plus_behavioural_core", "value": 0.0, "attribution": round(1.0, 4)}]

        else:  # di_stack_oof_lr_83, rr_di_stack_oof_lr_83, joint_stack_oof_lr_83
            lgb_m, xgb_m, st_m = bundle["lgbm"], bundle["xgb"], bundle["stacker"]
            pl = float(lgb_m.predict_proba(X_raw)[0, 1])
            px = float(xgb_m.predict_proba(X_raw)[0, 1])
            dt = _build_di_tensors(df_s.iloc[:1] if df_s is not None else None, df_f.iloc[:1], X_sc, plen)
            ig = _di_easp_ig_row(bundle["easp"], float(bundle["tau"]), dt, m_steps=ig_steps)
            pe = float(expit(ig["f_x"]))
            X_meta = np.array([[logit(np.clip(pl, 1e-6, 1 - 1e-6)), logit(np.clip(px, 1e-6, 1 - 1e-6)), logit(np.clip(pe, 1e-6, 1 - 1e-6)), float(np.log1p(plen[0]))]], dtype=np.float32)
            p_raw_val = float(st_m.predict_proba(X_meta)[0, 1])

            s_l, _ = _tree_shap_margin_row(lgb_m, X_raw[0])
            s_x, _ = _tree_shap_margin_row(xgb_m, X_raw[0])
            coef = np.asarray(st_m.coef_[0], dtype=np.float64)
            attr_vec = coef[0] * s_l + coef[1] * s_x + coef[2] * ig["tab_attr"]
            completeness_err = round(float(ig["completeness_error"]), 6)
            exp_method = "Unified OOF Logit Stacker Unrolling (TreeSHAP [LGB+XGB] + Gauss-Legendre IG [DI-EASP])"
            baseline_cfg = {
                "meta_coefficients": [round(float(v), 5) for v in coef],
                "trees_baseline": "empirical_treeshap_expectation",
                "neural_baseline": "zero_scaled_reference_sequence_zero_emb",
                "phase11_caveat": "Tree and neural reference baselines differ in natural units; combined linearly through calibrated meta-logits.",
            }
            warnings.append("TreeSHAP empirical expectation differs from EASP-Net zero-reference IG baseline (per Phase 11 audit).")
            seq_evs = df_s.iloc[0]["seq_event_ids"] if df_s is not None else [1]
            ev_attr_out = [
                {
                    "step": idx,
                    "event_type": "view" if int(seq_evs[idx]) == 1 else "cart",
                    "attribution_score": round(float(coef[2] * ig["event_scores"][idx]), 6),
                    "attention_weight": round(float(ig["attention_weights"][idx]), 6),
                }
                for idx in range(len(ig["event_scores"]))
            ]
            global_imp = _global_importance_items(lgb_m, cols, top_k)

    elif model_id in ("lgbm_v3", "rr_lgbm_v3"):
        lgb_m = bundle["lgbm"]
        p_raw_val = float(lgb_m.predict_proba(X_raw)[0, 1])
        attr_vec, phi0 = _tree_shap_margin_row(lgb_m, X_raw[0])
        completeness_err = round(abs((float(logit(np.clip(p_raw_val, 1e-6, 1 - 1e-6))) - phi0) - float(attr_vec.sum())), 6)
        exp_method = "TreeSHAP (exact margin space)"
        baseline_cfg = {"tree_shap_baseline": "empirical_training_expectation", "expected_margin": round(phi0, 6)}
        global_imp = _global_importance_items(lgb_m, cols, top_k)

    elif model_id == "stack_oof_lgb":
        lgb_m, st_lgb = bundle["lgbm"], bundle["stacker"]
        p_raw_val = float(lgb_m.predict_proba(X_raw)[0, 1])
        attr_vec, phi0 = _tree_shap_margin_row(lgb_m, X_raw[0])
        meta_imp = np.asarray(st_lgb.feature_importances_, dtype=np.float64)
        exp_method = "Two-level TreeSHAP (stack_oof_lgb meta-weights + base lgbm_v3 local SHAP)"
        baseline_cfg = {"meta_lgb_base_importances": [float(v) for v in meta_imp], "expected_margin": round(phi0, 6)}
        global_imp = _global_importance_items(lgb_m, cols, top_k)
        warnings.append("Tree-based meta-stacker introduces non-linear base-model interactions; base lgbm_v3 local attributions reported.")

    elif model_id in ("easp_v3", "rr_easp_net"):
        scaler = bundle.get("scaler")
        X_sc = np.clip(scaler.transform(X_raw), -20.0, 20.0).astype(np.float32) if scaler is not None else np.clip(X_raw, -20.0, 20.0).astype(np.float32)
        st = _build_5stream_tensors(df_s.iloc[:1] if df_s is not None else None, 1, X_sc, plen, easp_mod=bundle["easp"])
        ig = _v3_easp_ig_row(bundle["easp"], float(bundle["tau"]), st, m_steps=ig_steps)
        p_raw_val = float(expit(ig["f_x"]))
        attr_vec = ig["tab_attr"]
        completeness_err = round(ig["completeness_error"], 6)
        exp_method = f"Gauss-Legendre Integrated Gradients (m={ig_steps}, logit space)"
        baseline_cfg = {"tabular_baseline": "zero_scaled_reference", "sequence_baseline": "zero_embedding", "f_base_logit": round(ig["f_base"], 6)}
        seq_evs = df_s.iloc[0]["seq_event_ids"] if df_s is not None else [1]
        ev_attr_out = [
            {
                "step": idx,
                "event_type": "view" if int(seq_evs[idx]) == 1 else "cart",
                "attribution_score": round(float(ig["event_scores"][idx]), 6),
                "attention_weight": round(float(ig["attention_weights"][idx]), 6),
            }
            for idx in range(len(ig["event_scores"]))
        ]
        abs_t = np.abs(attr_vec)
        order = np.argsort(abs_t)[::-1][:top_k]
        global_imp = [{"feature": cols[int(j)], "value": 0.0, "attribution": round(float(abs_t[int(j)] / (abs_t.sum() + 1e-9)), 6)} for j in order]

    elif model_id in ("ens_easp_lgb_xgb", "rr_ens_easp_lgb_xgb"):
        scaler = bundle.get("scaler")
        X_sc = np.clip(scaler.transform(X_raw), -20.0, 20.0).astype(np.float32) if scaler is not None else np.clip(X_raw, -20.0, 20.0).astype(np.float32)
        lgb_m, xgb_m = bundle["lgbm"], bundle["xgb"]
        pl = float(lgb_m.predict_proba(X_raw)[0, 1])
        px = float(xgb_m.predict_proba(X_raw)[0, 1])
        st = _build_5stream_tensors(df_s.iloc[:1] if df_s is not None else None, 1, X_sc, plen, easp_mod=bundle["easp"])
        ig = _v3_easp_ig_row(bundle["easp"], float(bundle["tau"]), st, m_steps=ig_steps)
        pe = float(expit(ig["f_x"]))
        p_raw_val = 0.20 * pe + 0.40 * pl + 0.40 * px

        s_l, _ = _tree_shap_margin_row(lgb_m, X_raw[0])
        s_x, _ = _tree_shap_margin_row(xgb_m, X_raw[0])
        # First-order probability-space Jacobian factors dp/dz = p*(1-p) aligned to 0.20 / 0.40 / 0.40 fusion weights
        w_e = 0.20 * pe * (1.0 - pe)
        w_l = 0.40 * pl * (1.0 - pl)
        w_x = 0.40 * px * (1.0 - px)
        attr_vec = w_e * ig["tab_attr"] + w_l * s_l + w_x * s_x
        completeness_err = round(float(ig["completeness_error"]), 6)
        exp_method = "Probability-Space Hybrid Ensemble Attribution (0.20*IG + 0.40*LGBM_SHAP + 0.40*XGB_SHAP)"
        baseline_cfg = {"fusion_weights": {"easp": 0.20, "lgbm": 0.40, "xgb": 0.40}, "ig_steps": ig_steps}
        seq_evs = df_s.iloc[0]["seq_event_ids"] if df_s is not None else [1]
        ev_attr_out = [
            {
                "step": idx,
                "event_type": "view" if int(seq_evs[idx]) == 1 else "cart",
                "attribution_score": round(float(w_e * ig["event_scores"][idx]), 6),
                "attention_weight": round(float(ig["attention_weights"][idx]), 6),
            }
            for idx in range(len(ig["event_scores"]))
        ]
        global_imp = _global_importance_items(lgb_m, cols, top_k)

    elif model_id in ("stack_oof_lr", "rr_stack_oof_lr"):
        scaler = bundle.get("scaler")
        X_sc = np.clip(scaler.transform(X_raw), -20.0, 20.0).astype(np.float32) if scaler is not None else np.clip(X_raw, -20.0, 20.0).astype(np.float32)
        lgb_m, xgb_m, pref_d, st_m = bundle["lgbm"], bundle["xgb"], bundle["prefix_lgbm"], bundle["stacker"]
        stage_lbl = f"{stage_out}%" if stage_out in (20, 40, 60, 80) else "60%"
        pref_m = pref_d[stage_lbl]

        pl = float(lgb_m.predict_proba(X_raw)[0, 1])
        px = float(xgb_m.predict_proba(X_raw)[0, 1])
        pp = float(pref_m.predict_proba(X_raw)[0, 1])
        st = _build_5stream_tensors(df_s.iloc[:1] if df_s is not None else None, 1, X_sc, plen, easp_mod=bundle["easp"])
        ig = _v3_easp_ig_row(bundle["easp"], float(bundle["tau"]), st, m_steps=ig_steps)
        pe = float(expit(ig["f_x"]))

        X_meta = np.array([[
            logit(np.clip(pl, 1e-6, 1 - 1e-6)),
            logit(np.clip(px, 1e-6, 1 - 1e-6)),
            logit(np.clip(pp, 1e-6, 1 - 1e-6)),
            logit(np.clip(pe, 1e-6, 1 - 1e-6)),
            float(np.log1p(plen[0])),
        ]], dtype=np.float32)
        p_raw_val = float(st_m.predict_proba(X_meta)[0, 1])

        s_l, _ = _tree_shap_margin_row(lgb_m, X_raw[0])
        s_x, _ = _tree_shap_margin_row(xgb_m, X_raw[0])
        s_p, _ = _tree_shap_margin_row(pref_m, X_raw[0])
        coef = np.asarray(st_m.coef_[0], dtype=np.float64)
        attr_vec = coef[0] * s_l + coef[1] * s_x + coef[2] * s_p + coef[3] * ig["tab_attr"]
        completeness_err = round(float(ig["completeness_error"]), 6)
        exp_method = "OOF Linear Meta-Stacker Exact Logit Unrolling (TreeSHAP [LGB+XGB+PrefixLGB] + Gauss-Legendre IG [EASP])"
        baseline_cfg = {
            "meta_coefficients": [round(float(v), 5) for v in coef],
            "routed_prefix_model": stage_lbl,
            "trees_baseline": "empirical_treeshap_expectation",
            "neural_baseline": "zero_scaled_reference",
        }
        seq_evs = df_s.iloc[0]["seq_event_ids"] if df_s is not None else [1]
        ev_attr_out = [
            {
                "step": idx,
                "event_type": "view" if int(seq_evs[idx]) == 1 else "cart",
                "attribution_score": round(float(coef[3] * ig["event_scores"][idx]), 6),
                "attention_weight": round(float(ig["attention_weights"][idx]), 6),
            }
            for idx in range(len(ig["event_scores"]))
        ]
        global_imp = _global_importance_items(lgb_m, cols, top_k)

    else:
        raise ExplainabilityUnsupportedError(f"Explainability engine does not support model '{model_id}'.")

    p_cal, _ = calibration_service.calibrate(
        np.array([p_raw_val]), model_id=model_id, method=calibration_method,
        source_domain=spec.dataset_domain, target_domain=merchant_domain,
    )
    pos, neg = _format_top_pos_neg(X_raw[0], attr_vec, cols, top_k)
    thr = float(spec.validation_thresholds["val_f1_opt"])

    return {
        "request_id": request_id,
        "session_id": sid_out,
        "model_id": spec.model_id,
        "model_version": spec.model_version,
        "feature_schema_version": spec.feature_schema_version,
        "prefix_stage": stage_out,
        "prediction_probability": round(float(p_cal[0]), 6),
        "uncalibrated_probability": round(float(p_raw_val), 6),
        "decision_threshold": round(thr, 6),
        "top_positive_contributions": pos,
        "top_negative_contributions": neg,
        "event_level_attributions": ev_attr_out,
        "global_feature_importance": global_imp,
        "local_vs_global_distinction": LOCAL_VS_GLOBAL_DISTINCTION,
        "prefix_stage_explanation": (
            f"Explanation reflects observed prefix up to {int(plen[0])} event(s)"
            + (f" ({stage_out}% prefix stage)." if stage_out else ".")
        ),
        "explanation_method": exp_method,
        "baseline_configuration": baseline_cfg,
        "completeness_error": completeness_err,
        "explanation_warnings": warnings,
        "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
    }
