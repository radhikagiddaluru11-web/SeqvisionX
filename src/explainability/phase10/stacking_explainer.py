"""Phase 12 Step 4C: Complete End-to-End Two-Level Explainer for Stacking Champion `stack_oof_lr`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from src.explainability.phase10.phase10_explainer import (
    Phase10ArtifactBundle,
    _extract_shap_matrix,
    align_and_validate_v3_features,
)


STACKER_SCOPE = (
    "Complete 2-level OOF LogisticRegression stacker (`stack_oof_lr`) explanation over "
    "base models [lgbm_v3, xgb_v3, prefix_lgb_v3, easp_v3] and log1p(prefix_len) in final stacker logit space"
)

STACKER_LIMITATIONS = (
    "Stacker feature/event attributions unroll TreeSHAP (unscaled empirical population baseline) and "
    "EASP-Net IG (scaled single train-reference baseline) through exact LogisticRegression meta-weights. "
    "Prefix-specific LightGBM base learners condition on completion-stage bucket ('20%'..'80%'). "
    "All values represent learned statistical sensitivity rather than causal effect."
)


class Phase10StackingExplainer:
    """Two-level exact explainability for Phase 10 champion `stack_oof_lr` (plus `stack_oof_lgb` meta SHAP)."""

    def __init__(self, bundle: Phase10ArtifactBundle | None = None) -> None:
        self.bundle = bundle if bundle is not None else Phase10ArtifactBundle()
        b = self.bundle
        self.feature_names = b.feature_names
        self.meta_coef = np.asarray(b.meta_lr.coef_[0], dtype=np.float64)  # [5]
        self.meta_intercept = float(b.meta_lr.intercept_[0])
        ths = b.val_thresholds.get("stack_oof_lr", {"th_05": 0.5, "th_acc_val": 0.4525, "th_f1_val": 0.155318})
        self.thresholds = {str(k): float(v) for k, v in ths.items()}

    def explain_batch(
        self,
        seq_dict: dict[str, torch.Tensor],
        X_raw_in: pd.DataFrame | pd.Series | dict[str, Any] | np.ndarray,
        stages: list[str] | np.ndarray,
        prefix_lens: np.ndarray | None = None,
        n_steps: int = 50,
        baseline_type: str = "train_reference",
    ) -> dict[str, Any]:
        """Compute exact predictions + Level-1 meta + Level-2 unrolled event/feature attributions."""
        b = self.bundle
        X_raw = align_and_validate_v3_features(X_raw_in, self.feature_names)
        seq_c = b.prepare_causal_sequences(seq_dict, X_raw, prefix_lens=prefix_lens)
        n = len(X_raw)
        stages_arr = np.asarray([str(s) for s in stages])
        if len(stages_arr) != n:
            raise ValueError(f"stages length {len(stages_arr)} != batch size {n}")
        for st in stages_arr:
            if st not in b.prefix_lgb_v3:
                raise ValueError(f"Unknown prefix stage '{st}'. Expected one of {list(b.prefix_lgb_v3.keys())}.")

        pl_arr = seq_c["prefix_len"].numpy().astype(np.float64)

        # 1. Exact Base Predictions & Log-Odds TreeSHAP Margins
        p_lgb = np.asarray(b.lgbm_v3.predict_proba(X_raw)[:, 1], dtype=np.float64)
        l_lgb = np.asarray(b.lgbm_v3.predict(X_raw, raw_score=True), dtype=np.float64)
        phi_lgb = _extract_shap_matrix(b.sh_lgbm_raw.shap_values(X_raw))

        p_xgb = np.asarray(b.xgb_v3.predict_proba(X_raw)[:, 1], dtype=np.float64)
        l_xgb = np.asarray(b.xgb_v3.predict(X_raw, output_margin=True), dtype=np.float64)
        phi_xgb = _extract_shap_matrix(b.sh_xgb_raw.shap_values(X_raw))

        p_pref = np.zeros(n, dtype=np.float64)
        l_pref = np.zeros(n, dtype=np.float64)
        phi0_pref = np.zeros(n, dtype=np.float64)
        phi_pref = np.zeros((n, b.n_features), dtype=np.float64)
        for st in np.unique(stages_arr):
            m = stages_arr == st
            clf_s = b.prefix_lgb_v3[st]
            p_pref[m] = clf_s.predict_proba(X_raw[m])[:, 1]
            l_pref[m] = clf_s.predict(X_raw[m], raw_score=True)
            phi0_pref[m] = b.phi0_pref_raw[st]
            phi_pref[m] = _extract_shap_matrix(b.sh_pref_raw[st].shap_values(X_raw[m]))

        # 2. EASP-NetV3 Integrated Gradients in Logit Space
        ig_res = b.batched_easp_ig(seq_c, n_steps=n_steps, baseline_type=baseline_type, target_space="logit")
        p_easp = ig_res["fx_prob"]
        l_easp = ig_res["fx_logit"]
        b_easp = ig_res["fb_logit"]

        # 3. Exact Meta-Learner Inputs & Inference (phase10_error_outage_final.py lines 394-403)
        z_lgb = logit(np.clip(p_lgb, 1e-6, 1.0 - 1e-6))
        z_xgb = logit(np.clip(p_xgb, 1e-6, 1.0 - 1e-6))
        z_pref = logit(np.clip(p_pref, 1e-6, 1.0 - 1e-6))
        z_easp = logit(np.clip(p_easp, 1e-6, 1.0 - 1e-6))
        z_len = np.log1p(pl_arr)

        X_meta = np.column_stack([z_lgb, z_xgb, z_pref, z_easp, z_len]).astype(np.float32)
        p_stack_lr = np.asarray(b.meta_lr.predict_proba(X_meta)[:, 1], dtype=np.float64)
        xm64 = X_meta.astype(np.float64)
        l_stack_lr = self.meta_intercept + xm64 @ self.meta_coef

        # Meta-Tree (`stack_oof_lgb`) probabilities & exact TreeSHAP meta attributions for completeness
        p_stack_lgb = np.asarray(b.meta_lgb.predict_proba(X_meta)[:, 1], dtype=np.float64)
        meta_lgb_shap = _extract_shap_matrix(b.sh_meta_lgb_raw.shap_values(X_meta))

        # 4. Exact Linear Unrolling Through Meta-Weights beta
        w0, w1, w2, w3, w4 = self.meta_coef
        l0_stack = (
            self.meta_intercept
            + w0 * b.phi0_lgbm_raw
            + w1 * b.phi0_xgb_raw
            + w2 * phi0_pref
            + w3 * b_easp
            + w4 * b.mean_log1p_k
        )
        p0_stack = expit(l0_stack)

        # Level-1 Meta Contributions (sum identically to l_stack_lr - l0_stack)
        meta_contrib = np.column_stack([
            w0 * (xm64[:, 0] - b.phi0_lgbm_raw),
            w1 * (xm64[:, 1] - b.phi0_xgb_raw),
            w2 * (xm64[:, 2] - phi0_pref),
            w3 * (xm64[:, 3] - b_easp),
            w4 * (xm64[:, 4] - b.mean_log1p_k),
        ])

        # Level-2 Unrolled Event & 125-Feature Attributions + log1p(k) meta term
        phi_ev_stack = w3 * ig_res["psi_ev"]  # [n, L]
        phi_feat_stack = w0 * phi_lgb + w1 * phi_xgb + w2 * phi_pref + w3 * ig_res["psi_tab"]  # [n, 125]
        len_meta_attr = w4 * (z_len - b.mean_log1p_k)  # [n]

        recon_logit = l0_stack + phi_ev_stack.sum(axis=1) + phi_feat_stack.sum(axis=1) + len_meta_attr
        recon_prob = expit(recon_logit)
        comp_logit_err = np.abs(recon_logit - l_stack_lr)
        prob_recon_err = np.abs(recon_prob - p_stack_lr)

        return {
            "model_identifier": "stack_oof_lr",
            "p_stack_lr": p_stack_lr,
            "l_stack_lr": l_stack_lr,
            "p_stack_lgb": p_stack_lgb,
            "meta_lgb_shap": meta_lgb_shap,
            "base_probs": {"lgbm_v3": p_lgb, "xgb_v3": p_xgb, "prefix_lgb_v3": p_pref, "easp_v3": p_easp},
            "meta_inputs": X_meta,
            "meta_contributions": meta_contrib,
            "l0_stack": l0_stack,
            "p0_stack": p0_stack,
            "event_attributions": phi_ev_stack,
            "feature_attributions": phi_feat_stack,
            "length_meta_attribution": len_meta_attr,
            "completeness_logit_errors": comp_logit_err,
            "prob_reconstruction_errors": prob_recon_err,
            "seq_clean": seq_c,
            "X_raw": X_raw,
            "attention_weights": ig_res["attention_weights"],
        }

    def explain_local(
        self,
        seq_sample: dict[str, torch.Tensor],
        X_raw_row: pd.DataFrame | pd.Series | dict[str, Any] | np.ndarray,
        stage: str,
        session_id: str,
        prefix_len: int | None = None,
        n_steps: int = 100,
        baseline_type: str = "train_reference",
        threshold_mode: str = "th_f1_val",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Produce rich JSON-serializable Step 5 local explanation for 1 validation customer prefix."""
        pl_arg = np.array([int(prefix_len)], dtype=int) if prefix_len is not None else None
        res = self.explain_batch(
            seq_sample, X_raw_row, stages=[stage], prefix_lens=pl_arg, n_steps=n_steps, baseline_type=baseline_type
        )
        b = self.bundle
        sc = res["seq_clean"]
        k_eff = int(sc["prefix_len"][0].item())
        p_pred = float(res["p_stack_lr"][0])
        th_val = float(self.thresholds.get(threshold_mode, self.thresholds.get("th_f1_val", 0.155318)))
        decision = "PURCHASE_INTENT" if p_pred >= th_val else "NON_PURCHASE"

        # Event details strictly 0..k_eff-1
        inv_v = b.easp_ig.inv_vocabs
        ev_ids = sc["event_ids"][0, :k_eff].numpy()
        c1_ids = sc["cat1_ids"][0, :k_eff].numpy()
        c2_ids = sc["cat2_ids"][0, :k_eff].numpy()
        br_ids = sc["brand_ids"][0, :k_eff].numpy()
        ct_arr = sc["cont_feats"][0, :k_eff].numpy()
        ev_attr = res["event_attributions"][0, :k_eff]
        attn = res["attention_weights"][0, :k_eff]

        events = []
        for t in range(k_eff):
            events.append({
                "event_position": t + 1,
                "event_type": inv_v["event_type"].get(int(ev_ids[t]), "view"),
                "category_l1": inv_v["category_l1"].get(int(c1_ids[t]), "unknown"),
                "category_l2": inv_v["category_l2"].get(int(c2_ids[t]), "unknown"),
                "brand": inv_v["brand"].get(int(br_ids[t]), "unknown"),
                "price": round(float(np.expm1(max(0.0, ct_arr[t, 0]))), 2),
                "inter_event_sec": round(float(np.expm1(max(0.0, ct_arr[t, 2]))), 1),
                "attention_weight": round(float(attn[t]), 5),
                "stacker_logit_attribution": round(float(ev_attr[t]), 6),
            })

        f_attr = res["feature_attributions"][0]
        x_vals = res["X_raw"][0]
        feat_rows = [
            {
                "feature": self.feature_names[j],
                "value": round(float(x_vals[j]), 5),
                "attribution": round(float(f_attr[j]), 6),
            }
            for j in range(b.n_features)
        ]
        top_pos = sorted([r for r in feat_rows if r["attribution"] > 0], key=lambda d: d["attribution"], reverse=True)[:top_k]
        top_neg = sorted([r for r in feat_rows if r["attribution"] < 0], key=lambda d: d["attribution"])[:top_k]
        top_events = sorted(events, key=lambda d: abs(d["stacker_logit_attribution"]), reverse=True)[:top_k]

        mc = res["meta_contributions"][0]
        meta_labels = ["lgbm_v3_logit", "xgb_v3_logit", "prefix_lgb_v3_logit", "easp_v3_logit", "log1p_prefix_len"]
        return {
            "model_identifier": "stack_oof_lr",
            "session_id": str(session_id),
            "observation_percentage": str(stage),
            "observed_events_count": k_eff,
            "observed_sequence_pattern": " -> ".join(e["event_type"] for e in events),
            "predicted_purchase_probability": round(p_pred, 6),
            "predicted_logit": round(float(res["l_stack_lr"][0]), 6),
            "validation_selected_threshold": round(th_val, 6),
            "threshold_mode": threshold_mode,
            "prediction_decision": decision,
            "baseline_probability": round(float(res["p0_stack"][0]), 6),
            "baseline_logit": round(float(res["l0_stack"][0]), 6),
            "base_model_probabilities": {k: round(float(v[0]), 6) for k, v in res["base_probs"].items()},
            "meta_learner_weights": {lbl: round(float(w), 6) for lbl, w in zip(meta_labels, self.meta_coef)},
            "meta_learner_contributions": {lbl: round(float(c), 6) for lbl, c in zip(meta_labels, mc)},
            "stack_oof_lgb_reference": {
                "predicted_probability": round(float(res["p_stack_lgb"][0]), 6),
                "meta_shap_values": {lbl: round(float(v), 6) for lbl, v in zip(meta_labels, res["meta_lgb_shap"][0])},
            },
            "top_five_positive_contributors": top_pos,
            "top_five_negative_contributors": top_neg,
            "influential_observed_events": top_events,
            "all_observed_events": events,
            "length_meta_attribution": round(float(res["length_meta_attribution"][0]), 6),
            "completeness_logit_error": float(res["completeness_logit_errors"][0]),
            "probability_reconstruction_error": float(res["prob_reconstruction_errors"][0]),
            "explanation_scope": STACKER_SCOPE,
            "limitations": STACKER_LIMITATIONS,
        }
