"""Phase 12 Step 4D: Exact Probability-Space Explainer for Co-Champion Ensemble `ens_easp_lgb_xgb`."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from src.explainability.phase10.phase10_explainer import (
    Phase10ArtifactBundle,
    _extract_shap_matrix,
    align_and_validate_v3_features,
)


ENSEMBLE_SCOPE = (
    "Complete Probability-Space Ensemble `ens_easp_lgb_xgb` explanation "
    "(0.20*easp_v3 + 0.40*lgbm_v3 + 0.40*xgb_v3) using interventional probability TreeSHAP "
    "and probability-space Integrated Gradients"
)

ENSEMBLE_LIMITATIONS = (
    "Because `ens_easp_lgb_xgb` fuses base probabilities directly, all attributions operate in "
    "probability space (rather than log-odds) using a shared 50-sample stratified train background for "
    "TreeSHAP and train_reference IG for EASP-Net v3. Values indicate associational sensitivity, not causation."
)


class Phase10EnsembleExplainer:
    """Exact probability-space decomposition for `ens_easp_lgb_xgb` (w = 0.20 / 0.40 / 0.40)."""

    WEIGHTS = {"easp_v3": 0.20, "lgbm_v3": 0.40, "xgb_v3": 0.40}

    def __init__(self, bundle: Phase10ArtifactBundle | None = None) -> None:
        self.bundle = bundle if bundle is not None else Phase10ArtifactBundle()
        self.feature_names = self.bundle.feature_names
        if self.bundle.sh_lgbm_prob is None or self.bundle.sh_xgb_prob is None:
            raise ValueError("Probability-space interventional TreeSHAP explainers require prob_bg_X.")
        ths = self.bundle.val_thresholds.get("ens_easp_lgb_xgb", {"th_05": 0.5, "th_acc_val": 0.48, "th_f1_val": 0.155978})
        self.thresholds = {str(k): float(v) for k, v in ths.items()}

    def explain_batch(
        self,
        seq_dict: dict[str, torch.Tensor],
        X_raw_in: pd.DataFrame | pd.Series | dict[str, Any] | np.ndarray,
        prefix_lens: np.ndarray | None = None,
        n_steps: int = 50,
        baseline_type: str = "train_reference",
    ) -> dict[str, Any]:
        """Compute exact probability-weighted component, event & 125-feature attributions."""
        b = self.bundle
        X_raw = align_and_validate_v3_features(X_raw_in, self.feature_names)
        seq_c = b.prepare_causal_sequences(seq_dict, X_raw, prefix_lens=prefix_lens)

        w_e, w_l, w_x = self.WEIGHTS["easp_v3"], self.WEIGHTS["lgbm_v3"], self.WEIGHTS["xgb_v3"]

        # Exact Tree probabilities + interventional probability-space TreeSHAP
        p_lgb = np.asarray(b.lgbm_v3.predict_proba(X_raw)[:, 1], dtype=np.float64)
        phi_lgb_p = _extract_shap_matrix(b.sh_lgbm_prob.shap_values(X_raw))

        p_xgb = np.asarray(b.xgb_v3.predict_proba(X_raw)[:, 1], dtype=np.float64)
        phi_xgb_p = _extract_shap_matrix(b.sh_xgb_prob.shap_values(X_raw))

        # Exact EASPNetV3 probability-space Integrated Gradients
        ig_p = b.batched_easp_ig(seq_c, n_steps=n_steps, baseline_type=baseline_type, target_space="probability")
        p_easp = ig_p["fx_prob"]
        p0_easp = ig_p["fb_prob"]

        # Exact Probability Fusion
        p_ens = w_e * p_easp + w_l * p_lgb + w_x * p_xgb
        p0_ens = w_e * p0_easp + w_l * b.p0_lgbm_prob + w_x * b.p0_xgb_prob

        # Component probability shifts
        comp_shifts = {
            "easp_v3": w_e * (p_easp - p0_easp),
            "lgbm_v3": w_l * (p_lgb - b.p0_lgbm_prob),
            "xgb_v3": w_x * (p_xgb - b.p0_xgb_prob),
        }

        # Exact weighted event & feature attributions in probability space
        ev_prob = w_e * ig_p["psi_ev"]
        feat_prob = w_e * ig_p["psi_tab"] + w_l * phi_lgb_p + w_x * phi_xgb_p

        recon_p = p0_ens + ev_prob.sum(axis=1) + feat_prob.sum(axis=1)
        prob_err = np.abs(recon_p - p_ens)

        return {
            "model_identifier": "ens_easp_lgb_xgb",
            "p_ens": p_ens,
            "p0_ens": p0_ens,
            "component_probs": {"easp_v3": p_easp, "lgbm_v3": p_lgb, "xgb_v3": p_xgb},
            "component_prob_deltas_weighted": comp_shifts,
            "event_attributions_prob": ev_prob,
            "feature_attributions_prob": feat_prob,
            "easp_weighted_features_prob": w_e * ig_p["psi_tab"],
            "lgbm_weighted_features_prob": w_l * phi_lgb_p,
            "xgb_weighted_features_prob": w_x * phi_xgb_p,
            "prob_completeness_errors": prob_err,
            "seq_clean": seq_c,
            "X_raw": X_raw,
            "attention_weights": ig_p["attention_weights"],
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
        """Produce rich probability-space explanation for 1 validation prefix."""
        pl_arg = np.array([int(prefix_len)], dtype=int) if prefix_len is not None else None
        res = self.explain_batch(seq_sample, X_raw_row, prefix_lens=pl_arg, n_steps=n_steps, baseline_type=baseline_type)
        b = self.bundle
        sc = res["seq_clean"]
        k_eff = int(sc["prefix_len"][0].item())
        p_pred = float(res["p_ens"][0])
        th_val = float(self.thresholds.get(threshold_mode, self.thresholds.get("th_f1_val", 0.155978)))
        decision = "PURCHASE_INTENT" if p_pred >= th_val else "NON_PURCHASE"

        inv_v = b.easp_ig.inv_vocabs
        ev_ids = sc["event_ids"][0, :k_eff].numpy()
        c2_ids = sc["cat2_ids"][0, :k_eff].numpy()
        br_ids = sc["brand_ids"][0, :k_eff].numpy()
        ct_arr = sc["cont_feats"][0, :k_eff].numpy()
        ev_attr = res["event_attributions_prob"][0, :k_eff]
        attn = res["attention_weights"][0, :k_eff]

        events = []
        for t in range(k_eff):
            events.append({
                "event_position": t + 1,
                "event_type": inv_v["event_type"].get(int(ev_ids[t]), "view"),
                "category_l2": inv_v["category_l2"].get(int(c2_ids[t]), "unknown"),
                "brand": inv_v["brand"].get(int(br_ids[t]), "unknown"),
                "price": round(float(np.expm1(max(0.0, ct_arr[t, 0]))), 2),
                "attention_weight": round(float(attn[t]), 5),
                "ensemble_prob_attribution": round(float(ev_attr[t]), 6),
            })

        f_attr = res["feature_attributions_prob"][0]
        x_vals = res["X_raw"][0]
        feat_rows = [
            {
                "feature": self.feature_names[j],
                "value": round(float(x_vals[j]), 5),
                "attribution_prob": round(float(f_attr[j]), 6),
                "easp_share": round(float(res["easp_weighted_features_prob"][0, j]), 6),
                "lgbm_share": round(float(res["lgbm_weighted_features_prob"][0, j]), 6),
                "xgb_share": round(float(res["xgb_weighted_features_prob"][0, j]), 6),
            }
            for j in range(b.n_features)
        ]
        top_pos = sorted([r for r in feat_rows if r["attribution_prob"] > 0], key=lambda d: d["attribution_prob"], reverse=True)[:top_k]
        top_neg = sorted([r for r in feat_rows if r["attribution_prob"] < 0], key=lambda d: d["attribution_prob"])[:top_k]
        top_events = sorted(events, key=lambda d: abs(d["ensemble_prob_attribution"]), reverse=True)[:top_k]

        return {
            "model_identifier": "ens_easp_lgb_xgb",
            "session_id": str(session_id),
            "observation_percentage": str(stage),
            "observed_events_count": k_eff,
            "observed_sequence_pattern": " -> ".join(e["event_type"] for e in events),
            "predicted_purchase_probability": round(p_pred, 6),
            "validation_selected_threshold": round(th_val, 6),
            "threshold_mode": threshold_mode,
            "prediction_decision": decision,
            "baseline_probability": round(float(res["p0_ens"][0]), 6),
            "fusion_weights": dict(self.WEIGHTS),
            "component_probabilities": {k: round(float(v[0]), 6) for k, v in res["component_probs"].items()},
            "component_prob_contributions": {k: round(float(v[0]), 6) for k, v in res["component_prob_deltas_weighted"].items()},
            "top_five_positive_contributors": top_pos,
            "top_five_negative_contributors": top_neg,
            "influential_observed_events": top_events,
            "all_observed_events": events,
            "prob_completeness_error": float(res["prob_completeness_errors"][0]),
            "explanation_scope": ENSEMBLE_SCOPE,
            "limitations": ENSEMBLE_LIMITATIONS,
        }
