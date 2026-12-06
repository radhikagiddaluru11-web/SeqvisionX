"""Phase 2–5: Unified Explainable AI Engine for `hybrid_easp_lgbm` (EASPNetV2 + OptLightGBM_v2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from src.explainability.integrated_gradients import (
    DEFAULT_EASP_V2_CKPT,
    DEFAULT_TRAIN_PREFIXES,
    DEFAULT_TRAIN_V2_SCALED,
    DEFAULT_VOCAB_PATH,
    IntegratedGradientsEASPExplainer,
    compute_training_reference_stats,
)
from src.explainability.sequence_explainer import explain_sequence_events_ig
from src.explainability.shap_explainer import (
    DEFAULT_OPT_LGBM_CKPT,
    DEFAULT_OPT_SCHEMA_V2,
    StandaloneTreeSHAPExplainer,
    classify_purchase_tier,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCALER_V2 = PROJECT_ROOT / "checkpoints" / "optimization" / "tabular_scaler_v2.joblib"
DEFAULT_OPT_RESULTS = PROJECT_ROOT / "results" / "optimization" / "final_optimization_results.json"

HYBRID_SCOPE_LABEL = (
    "Unified Hybrid `hybrid_easp_lgbm` explanation (exact log-odds linear fusion "
    "w_easp * logit(p_easp) + w_lgbm * logit(p_lgbm) combining EASPNetV2 Integrated Gradients "
    "and OptLightGBM_v2 TreeSHAP)"
)

HYBRID_LIMITATION_NOTE = (
    "Attributions decompose the exact hybrid log-odds score into baseline + EASP-Net event-sequence "
    "contributions + fused tabular feature contributions (weighted by 0.15 EASP-Net / 0.85 LightGBM). "
    "EASP-Net operates in RobustScaler-normalized space from a single train-reference baseline while "
    "LightGBM TreeSHAP operates in unscaled split space from the empirical training expectation; "
    "furthermore, EASP-Net sequence events and engineered tabular summaries encode overlapping prefix "
    "history. All attributions measure statistical sensitivity rather than causal purchase triggers."
)


def _load_hybrid_fusion_config(results_config_path: Path | str = DEFAULT_OPT_RESULTS) -> dict[str, Any]:
    """Load frozen validation-selected fusion weight and operating thresholds."""
    p = Path(results_config_path)
    if not p.exists() or p.stat().st_size == 0:
        return {
            "w_easp": 0.15,
            "w_lgbm": 0.85,
            "thresholds": {"th_default_05": 0.50, "th_acc_val": 0.468, "th_f1_val": 0.151755},
        }
    raw = json.loads(p.read_text(encoding="utf-8"))
    w_easp = float(raw.get("blend_weight_easp", 0.15))
    ths = raw.get("selected_thresholds_val", {}).get(
        "hybrid_easp_lgbm",
        {"th_default_05": 0.50, "th_acc_val": 0.468, "th_f1_val": 0.151755},
    )
    return {
        "w_easp": w_easp,
        "w_lgbm": float(1.0 - w_easp),
        "thresholds": {str(k): float(v) for k, v in ths.items()},
    }


def _load_scaler_slice(
    scaler_path: Path | str,
    schema_path: Path | str,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract per-feature RobustScaler center/scale matching exact selected feature order."""
    sp = Path(scaler_path)
    scp = Path(schema_path)
    if not sp.exists() or not scp.exists():
        return None
    scaler = joblib.load(sp)
    schema = json.loads(scp.read_text(encoding="utf-8"))
    all_cols = [str(c) for c in schema.get("all_v2_cols", [])]
    if hasattr(scaler, "center_") and hasattr(scaler, "scale_"):
        center = np.asarray(scaler.center_, dtype=np.float64)
        scale = np.asarray(scaler.scale_, dtype=np.float64)
        if all_cols and all(c in all_cols for c in feature_names) and len(center) == len(all_cols):
            idx = [all_cols.index(c) for c in feature_names]
            return center[idx], scale[idx]
        if len(center) == len(feature_names):
            return center, scale
    return None


def compute_two_player_prob_shapley(
    w_easp: float,
    w_lgbm: float,
    l_easp: float,
    l_lgb: float,
    b_easp_logit: float,
    b_lgb_margin: float,
) -> tuple[float, float]:
    """Exact 2-player Shapley split of p_hyb - p_0_hyb through the sigmoid fusion function."""
    p_00 = float(expit(w_easp * b_easp_logit + w_lgbm * b_lgb_margin))
    p_10 = float(expit(w_easp * l_easp + w_lgbm * b_lgb_margin))
    p_01 = float(expit(w_easp * b_easp_logit + w_lgbm * l_lgb))
    p_11 = float(expit(w_easp * l_easp + w_lgbm * l_lgb))
    phi_easp = 0.5 * ((p_10 - p_00) + (p_11 - p_01))
    phi_lgbm = 0.5 * ((p_01 - p_00) + (p_11 - p_10))
    return float(phi_easp), float(phi_lgbm)


class HybridEASP_LGBMExplainer:
    """Unified, schema-configurable explainer for the `hybrid_easp_lgbm` log-odds fusion model."""

    def __init__(
        self,
        easp_checkpoint_path: Path | str = DEFAULT_EASP_V2_CKPT,
        lgbm_checkpoint_path: Path | str = DEFAULT_OPT_LGBM_CKPT,
        schema_path: Path | str = DEFAULT_OPT_SCHEMA_V2,
        scaler_path: Path | str = DEFAULT_SCALER_V2,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        results_config_path: Path | str = DEFAULT_OPT_RESULTS,
        w_easp: float | None = None,
        train_stats: dict[str, Any] | None = None,
        train_scaled_path: Path | str = DEFAULT_TRAIN_V2_SCALED,
        train_prefixes_path: Path | str = DEFAULT_TRAIN_PREFIXES,
        model_identifier: str = "hybrid_easp_lgbm",
    ) -> None:
        cfg = _load_hybrid_fusion_config(results_config_path)
        self.w_easp = float(cfg["w_easp"] if w_easp is None else w_easp)
        if not (0.0 < self.w_easp < 1.0):
            raise ValueError(f"Fusion weight w_easp must lie strictly in (0, 1), got {self.w_easp}.")
        self.w_lgbm = float(1.0 - self.w_easp)
        self.thresholds = cfg["thresholds"]
        self.model_identifier = model_identifier

        self.lgbm_explainer = StandaloneTreeSHAPExplainer(
            checkpoint_path=lgbm_checkpoint_path,
            schema_path=schema_path,
            model_identifier="opt_lightgbm_v2",
        )
        self.feature_names = list(self.lgbm_explainer.feature_names)
        self.n_features = len(self.feature_names)

        if train_stats is None and Path(train_scaled_path).exists() and Path(train_prefixes_path).exists():
            train_stats = compute_training_reference_stats(
                self.feature_names,
                train_scaled_path=train_scaled_path,
                train_prefixes_path=train_prefixes_path,
                sample_n=20000,
                seed=42,
            )

        self.easp_explainer = IntegratedGradientsEASPExplainer(
            checkpoint_path=easp_checkpoint_path,
            schema_path=schema_path,
            vocab_path=vocab_path,
            train_stats=train_stats,
            model_identifier="opt_easp_net_v2",
        )
        if self.easp_explainer.feature_names != self.feature_names:
            raise ValueError(
                "Schema mismatch between EASP-Net and LightGBM components: feature ordering differs."
            )

        self.scaler_slice = _load_scaler_slice(scaler_path, schema_path, self.feature_names)
        self.default_threshold = float(self.thresholds.get("th_acc_val", 0.468))

    def _prepare_tabular_pair(
        self,
        tabular_unscaled: np.ndarray | pd.DataFrame | dict[str, float] | None,
        tabular_scaled: torch.Tensor | np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate & align exact [1, D] unscaled float32 (LGBM) and scaled [-20, 20] float32 (EASP)."""
        if tabular_unscaled is not None:
            if isinstance(tabular_unscaled, dict):
                df = pd.DataFrame([tabular_unscaled])
                x_raw = self.lgbm_explainer.align_and_validate_features(df)
            elif isinstance(tabular_unscaled, pd.Series):
                df = pd.DataFrame([tabular_unscaled.to_dict()])
                x_raw = self.lgbm_explainer.align_and_validate_features(df)
            else:
                x_raw = self.lgbm_explainer.align_and_validate_features(tabular_unscaled)
            if x_raw.shape[0] != 1:
                raise ValueError(f"Single-sample hybrid explanation expects 1 row, got {x_raw.shape[0]}.")
        else:
            x_raw = None

        if tabular_scaled is not None:
            ts = tabular_scaled.detach().cpu().numpy() if isinstance(tabular_scaled, torch.Tensor) else np.asarray(tabular_scaled)
            ts = np.asarray(ts, dtype=np.float32)
            if ts.ndim == 1:
                ts = ts.reshape(1, -1)
            if ts.shape != (1, self.n_features):
                raise ValueError(f"Scaled tabular shape mismatch: got {ts.shape}, expected (1, {self.n_features}).")
            if np.isnan(ts).any() or np.isinf(ts).any():
                raise ValueError("Scaled tabular tensor contains NaN or Inf values.")
            x_sc = ts
        elif x_raw is not None:
            if self.scaler_slice is not None:
                center, scale = self.scaler_slice
                x_sc = np.clip((x_raw.astype(np.float64) - center) / scale, -20.0, 20.0).astype(np.float32)
            else:
                x_sc = np.clip(x_raw, -20.0, 20.0).astype(np.float32)
        else:
            raise ValueError("At least one of tabular_unscaled or sequence_sample['tabular'] must be provided.")

        if x_raw is None:
            if self.scaler_slice is not None:
                center, scale = self.scaler_slice
                x_raw = (x_sc.astype(np.float64) * scale + center).astype(np.float32)
            else:
                x_raw = x_sc.copy()

        return x_raw, x_sc

    def _prepare_causal_sequence(
        self,
        sequence_sample: dict[str, Any],
        prefix_len: int | None,
        x_sc: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        """Enforce strict prefix boundary (0 <= t < k_eff) so future tokens are zeroed out."""
        required_seq = ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask")
        for key in required_seq:
            if key not in sequence_sample:
                raise ValueError(f"Missing required sequence tensor key: '{key}'")

        clean: dict[str, torch.Tensor] = {}
        for key in required_seq:
            val = sequence_sample[key]
            t = val.detach().cpu().clone() if isinstance(val, torch.Tensor) else torch.as_tensor(val).clone()
            if key == "cont_feats" and t.ndim == 2:
                t = t.unsqueeze(0)
            elif key != "cont_feats" and t.ndim == 1:
                t = t.unsqueeze(0)
            clean[key] = t

        mask_bool = clean["mask"].bool()
        k_mask = int(mask_bool.sum().item())
        L = int(clean["event_ids"].shape[1])

        if prefix_len is not None:
            k_eff = int(prefix_len)
            if k_eff <= 0 or k_eff > L:
                raise ValueError(f"prefix_len must satisfy 1 <= prefix_len <= {L}, got {k_eff}.")
            if k_eff > k_mask:
                raise ValueError(
                    f"Requested prefix_len={k_eff} exceeds observed mask length k_mask={k_mask}."
                )
            # Zero out any tokens at t >= k_eff cleanly (causal boundary guard)
            if k_eff < k_mask:
                for key in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids"):
                    clean[key][:, k_eff:] = 0
                clean["cont_feats"][:, k_eff:, :] = 0.0
                mask_bool[:, k_eff:] = False
        else:
            k_eff = k_mask
            if "prefix_len" in sequence_sample:
                raw_plen = sequence_sample["prefix_len"]
                p_val = int(raw_plen.item() if isinstance(raw_plen, torch.Tensor) else raw_plen)
                if p_val != k_eff:
                    raise ValueError(
                        f"Inconsistent prefix_len={p_val} vs observed mask events={k_eff}."
                    )

        clean["mask"] = mask_bool
        clean["tabular"] = torch.from_numpy(np.array(x_sc[0], dtype=np.float32, copy=True))
        clean["prefix_len"] = torch.tensor(k_eff, dtype=torch.long)
        return clean

    def predict_hybrid(
        self,
        sequence_sample: dict[str, Any],
        prefix_len: int | None = None,
        tabular_unscaled: np.ndarray | pd.DataFrame | dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Run exact inference replicating `hybrid_easp_lgbm` from `phase5_6_7_pipeline.py`."""
        x_raw, x_sc = self._prepare_tabular_pair(tabular_unscaled, sequence_sample.get("tabular"))
        causal_seq = self._prepare_causal_sequence(sequence_sample, prefix_len, x_sc)
        s_valid = self.easp_explainer._validate_sample(causal_seq)

        with torch.no_grad():
            out = self.easp_explainer.model(
                s_valid["event_ids"],
                s_valid["cat1_ids"],
                s_valid["cat2_ids"],
                s_valid["brand_ids"],
                s_valid["cont_feats"],
                s_valid["mask"],
                s_valid["tabular"],
                s_valid["prefix_len"].float(),
                tau=self.easp_explainer.best_tau,
            )
            l_easp = float(out["logits"][0].item())
            p_easp = float(torch.sigmoid(out["logits"][0]).item())

        p_lgb = float(self.lgbm_explainer.model.predict_proba(x_raw)[0, 1])
        try:
            l_lgb = float(self.lgbm_explainer.model.predict(x_raw, raw_score=True)[0])
        except TypeError:
            pc = float(np.clip(p_lgb, 1e-12, 1.0 - 1e-12))
            l_lgb = float(np.log(pc / (1.0 - pc)))

        p_easp_clip = float(np.clip(p_easp, 1e-6, 1.0 - 1e-6))
        p_lgb_clip = float(np.clip(p_lgb, 1e-6, 1.0 - 1e-6))
        l_easp_clip = float(logit(p_easp_clip))
        l_lgb_clip = float(logit(p_lgb_clip))
        l_hyb = float(self.w_easp * l_easp_clip + self.w_lgbm * l_lgb_clip)
        p_hyb = float(expit(l_hyb))

        return {
            "causal_sample": causal_seq,
            "x_raw": x_raw,
            "x_sc": x_sc,
            "easp_logit": l_easp,
            "easp_logit_clipped": l_easp_clip,
            "easp_probability": p_easp,
            "lgbm_margin": l_lgb,
            "lgbm_logit_clipped": l_lgb_clip,
            "lgbm_probability": p_lgb,
            "hybrid_logit": l_hyb,
            "hybrid_probability": p_hyb,
            "clip_logit_residual": float((self.w_easp * (l_easp_clip - l_easp)) + (self.w_lgbm * (l_lgb_clip - l_lgb))),
        }

    def explain_hybrid_prediction(
        self,
        sequence_sample: dict[str, Any],
        prefix_len: int | None = None,
        tabular_unscaled: np.ndarray | pd.DataFrame | dict[str, float] | None = None,
        n_steps: int = 50,
        baseline_type: str = "train_reference",
        top_k: int = 10,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Compute mathematically consistent unified attribution for one `hybrid_easp_lgbm` prediction."""
        if baseline_type == "train_reference" and self.easp_explainer.train_stats is None:
            baseline_type = "padding_aware_median"

        pred = self.predict_hybrid(sequence_sample, prefix_len=prefix_len, tabular_unscaled=tabular_unscaled)
        causal_seq = pred["causal_sample"]
        x_raw = pred["x_raw"]
        x_sc = pred["x_sc"]

        # 1. Exact LightGBM TreeSHAP in unscaled feature space -> log-odds margin
        lgb_batch = self.lgbm_explainer.explain_batch(x_raw)
        phi_lgb = lgb_batch["shap_values"][0]  # [D]
        phi0_lgb = float(lgb_batch["base_value"])

        # 2. Exact EASP-Net Integrated Gradients in post-embedding + scaled tabular space -> logit
        easp_ig = explain_sequence_events_ig(
            self.easp_explainer,
            causal_seq,
            n_steps=n_steps,
            baseline_type=baseline_type,
            target_space="logit",
            top_k_features=self.n_features,
        )
        raw_ig = self.easp_explainer.attribute(
            causal_seq,
            n_steps=n_steps,
            baseline_type=baseline_type,
            target_space="logit",
        )
        k_eff = int(raw_ig["k_eff"])
        psi_ev = raw_ig["event_total_attributions"][:k_eff]  # [k_eff]
        psi_tab = raw_ig["tabular_attributions"]  # [D]
        b_easp_logit = float(raw_ig["baseline_logit"])

        # 3. Exact Log-Odds Linear Fusion Weighting
        w_e = self.w_easp
        w_l = self.w_lgbm
        hybrid_baseline_logit = float(w_e * b_easp_logit + w_l * phi0_lgb)
        hybrid_baseline_prob = float(expit(hybrid_baseline_logit))

        hybrid_event_vec = w_e * psi_ev  # [k_eff]
        easp_tab_weighted = w_e * psi_tab  # [D]
        lgbm_tab_weighted = w_l * phi_lgb  # [D]
        hybrid_feat_vec = easp_tab_weighted + lgbm_tab_weighted  # [D]

        event_sum_hyb = float(np.sum(hybrid_event_vec))
        feat_sum_hyb = float(np.sum(hybrid_feat_vec))
        attr_total_delta = float(event_sum_hyb + feat_sum_hyb)
        reconstructed_logit = float(hybrid_baseline_logit + attr_total_delta)
        reconstructed_prob = float(expit(reconstructed_logit))

        expected_logit_delta = float(pred["hybrid_logit"] - hybrid_baseline_logit)
        completeness_logit_err = float(abs(attr_total_delta - expected_logit_delta))
        completeness_rel_err = float(completeness_logit_err / max(1e-6, abs(expected_logit_delta)))
        prob_recon_err = float(abs(reconstructed_prob - pred["hybrid_probability"]))

        # Component logit & probability contributions
        easp_logit_delta_hyb = float(w_e * (pred["easp_logit_clipped"] - b_easp_logit))
        lgbm_logit_delta_hyb = float(w_l * (pred["lgbm_logit_clipped"] - phi0_lgb))
        p_shap_easp, p_shap_lgbm = compute_two_player_prob_shapley(
            w_easp=w_e,
            w_lgbm=w_l,
            l_easp=pred["easp_logit_clipped"],
            l_lgb=pred["lgbm_logit_clipped"],
            b_easp_logit=b_easp_logit,
            b_lgb_margin=phi0_lgb,
        )

        # Build event-level hybrid view (strictly 0 <= t < k_eff)
        abs_ev_total = float(np.sum(np.abs(hybrid_event_vec)))
        ev_denom = max(1e-12, abs_ev_total)
        hybrid_events: list[dict[str, Any]] = []
        for t, ev_row in enumerate(easp_ig["events"]):
            h_attr = float(hybrid_event_vec[t])
            cb = ev_row["component_breakdown"]
            hybrid_events.append({
                "event_position": ev_row["event_position"],
                "event_type": ev_row["event_type"],
                "category_l1": ev_row["category_l1"],
                "category_l2": ev_row["category_l2"],
                "brand": ev_row["brand"],
                "price": ev_row["price"],
                "inter_event_sec": ev_row["inter_event_sec"],
                "attention_weight": ev_row["attention_weight"],
                "hybrid_attribution": round(h_attr, 6),
                "easp_raw_attribution": ev_row["total_attribution"],
                "positive_contribution": round(max(0.0, h_attr), 6),
                "negative_contribution": round(min(0.0, h_attr), 6),
                "relative_importance": round(h_attr / ev_denom if abs_ev_total > 1e-12 else 0.0, 6),
                "weighted_component_breakdown": {k: round(float(w_e * v), 6) for k, v in cb.items()},
            })

        ranked_events = sorted(hybrid_events, key=lambda d: abs(d["hybrid_attribution"]), reverse=True)

        # Build feature-level hybrid view (preserving exact 89-feature schema order)
        feat_rows: list[dict[str, Any]] = []
        abs_all_inputs = max(1e-12, float(np.sum(np.abs(hybrid_event_vec)) + np.sum(np.abs(hybrid_feat_vec))))
        for j, fname in enumerate(self.feature_names):
            h_f = float(hybrid_feat_vec[j])
            e_f = float(easp_tab_weighted[j])
            l_f = float(lgbm_tab_weighted[j])
            feat_rows.append({
                "feature": fname,
                "actual_value": round(float(x_raw[0, j]), 5),
                "scaled_value": round(float(x_sc[0, j]), 5),
                "hybrid_attribution": round(h_f, 6),
                "easp_component_attribution": round(e_f, 6),
                "lgbm_component_attribution": round(l_f, 6),
                "easp_raw_ig": round(float(psi_tab[j]), 6),
                "lgbm_raw_shap": round(float(phi_lgb[j]), 6),
                "abs_magnitude": round(abs(h_f), 6),
                "relative_share": round(abs(h_f) / abs_all_inputs, 6),
            })

        top_positive_features = sorted(
            [f for f in feat_rows if f["hybrid_attribution"] > 0.0],
            key=lambda d: d["hybrid_attribution"],
            reverse=True,
        )[:top_k]
        top_negative_features = sorted(
            [f for f in feat_rows if f["hybrid_attribution"] < 0.0],
            key=lambda d: d["hybrid_attribution"],
        )[:top_k]

        th_use = float(self.default_threshold if threshold is None else threshold)
        cat, conf = classify_purchase_tier(pred["hybrid_probability"], th_use)
        seq_str = " -> ".join(ev["event_type"] for ev in hybrid_events)

        return {
            "model_identifier": self.model_identifier,
            "explanation_scope": HYBRID_SCOPE_LABEL,
            "limitations": HYBRID_LIMITATION_NOTE,
            "feature_schema_count": self.n_features,
            "prefix_length": k_eff,
            "observed_sequence_pattern": seq_str,
            "decision_threshold_acc": th_use,
            "decision_threshold_f1": float(self.thresholds.get("th_f1_val", 0.151755)),
            "prediction_category": cat,
            "prediction_confidence": conf,
            "hybrid_probability": round(pred["hybrid_probability"], 6),
            "hybrid_logit": round(pred["hybrid_logit"], 6),
            "easp_net_probability": round(pred["easp_probability"], 6),
            "easp_net_logit": round(pred["easp_logit"], 6),
            "lightgbm_probability": round(pred["lgbm_probability"], 6),
            "lightgbm_logit": round(pred["lgbm_margin"], 6),
            "fusion_info": {
                "mechanism": "convex_linear_log_odds_fusion",
                "w_easp_net": self.w_easp,
                "w_lightgbm": self.w_lgbm,
                "easp_adaptive_gate_seq_weight": easp_ig["adaptive_gate_seq_weight"],
                "easp_adaptive_gate_tab_weight": easp_ig["adaptive_gate_tab_weight"],
            },
            "component_contributions": {
                "easp_net_logit_delta_weighted": round(easp_logit_delta_hyb, 6),
                "lightgbm_logit_delta_weighted": round(lgbm_logit_delta_hyb, 6),
                "easp_net_prob_shapley": round(p_shap_easp, 6),
                "lightgbm_prob_shapley": round(p_shap_lgbm, 6),
                "hybrid_event_stream_logit_sum": round(event_sum_hyb, 6),
                "hybrid_tabular_stream_logit_sum": round(feat_sum_hyb, 6),
                "easp_tabular_weighted_sum": round(float(np.sum(easp_tab_weighted)), 6),
                "lightgbm_tabular_weighted_sum": round(float(np.sum(lgbm_tab_weighted)), 6),
            },
            "baselines": {
                "easp_baseline_type": baseline_type,
                "easp_baseline_logit": round(b_easp_logit, 6),
                "easp_baseline_probability": round(float(expit(b_easp_logit)), 6),
                "lightgbm_shap_base_margin": round(phi0_lgb, 6),
                "lightgbm_shap_base_probability": round(float(expit(phi0_lgb)), 6),
                "hybrid_baseline_logit": round(hybrid_baseline_logit, 6),
                "hybrid_baseline_probability": round(hybrid_baseline_prob, 6),
            },
            "completeness": {
                "n_steps": int(n_steps),
                "reconstructed_hybrid_logit": round(reconstructed_logit, 6),
                "reconstructed_hybrid_probability": round(reconstructed_prob, 6),
                "hybrid_logit_completeness_abs_error": float(completeness_logit_err),
                "hybrid_logit_completeness_rel_error": float(completeness_rel_err),
                "hybrid_prob_reconstruction_error": float(prob_recon_err),
                "lgbm_shap_margin_error": float(lgb_batch["max_margin_additivity_error"]),
                "easp_ig_logit_error": float(raw_ig["completeness_abs_error"]),
                "clip_logit_residual": float(pred["clip_logit_residual"]),
            },
            "events": hybrid_events,
            "most_influential_events": ranked_events[: min(5, len(ranked_events))],
            "top_positive_features": top_positive_features,
            "top_negative_features": top_negative_features,
            "all_feature_attributions": feat_rows,
            "raw_vectors": {
                "hybrid_event_attributions": hybrid_event_vec,
                "hybrid_feature_attributions": hybrid_feat_vec,
                "easp_weighted_feature_attributions": easp_tab_weighted,
                "lgbm_weighted_feature_attributions": lgbm_tab_weighted,
                "easp_raw_event_attributions": psi_ev,
                "easp_raw_feature_attributions": psi_tab,
                "lgbm_raw_shap_values": phi_lgb,
                "attention_weights": raw_ig["attention_weights"][:k_eff],
            },
        }


def explain_hybrid_prediction(
    sequence_sample: dict[str, Any],
    prefix_len: int | None = None,
    tabular_unscaled: np.ndarray | pd.DataFrame | dict[str, float] | None = None,
    explainer: HybridEASP_LGBMExplainer | None = None,
    n_steps: int = 50,
    baseline_type: str = "train_reference",
    top_k: int = 10,
) -> dict[str, Any]:
    """Top-level functional entrypoint returning unified explanation for `hybrid_easp_lgbm`."""
    eng = explainer if explainer is not None else HybridEASP_LGBMExplainer()
    return eng.explain_hybrid_prediction(
        sequence_sample=sequence_sample,
        prefix_len=prefix_len,
        tabular_unscaled=tabular_unscaled,
        n_steps=n_steps,
        baseline_type=baseline_type,
        top_k=top_k,
    )


def analyze_hybrid_prefix_progression(
    explainer: HybridEASP_LGBMExplainer,
    stage_inputs: dict[float, tuple[dict[str, Any], np.ndarray]],
    session_id: str,
    true_target: int,
    n_steps: int = 100,
    baseline_type: str = "train_reference",
) -> dict[str, Any]:
    """Track hybrid, EASP-Net, and LightGBM probabilities and attributions across 20%/40%/60%/80% prefixes."""
    stages_out: list[dict[str, Any]] = []
    prev_ev_vec: np.ndarray | None = None
    prev_feat_vec: np.ndarray | None = None

    for ratio in sorted(stage_inputs.keys()):
        seq_s, x_raw = stage_inputs[ratio]
        exp = explainer.explain_hybrid_prediction(
            sequence_sample=seq_s,
            tabular_unscaled=x_raw,
            n_steps=n_steps,
            baseline_type=baseline_type,
            top_k=6,
        )
        ev_vec = exp["raw_vectors"]["hybrid_event_attributions"]
        feat_vec = exp["raw_vectors"]["hybrid_feature_attributions"]

        ev_cos = None
        if prev_ev_vec is not None:
            m = min(len(prev_ev_vec), len(ev_vec))
            v1, v2 = prev_ev_vec[:m], ev_vec[:m]
            d = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            ev_cos = round(float(np.dot(v1, v2) / d), 4) if d > 1e-12 else 0.0

        feat_cos = None
        if prev_feat_vec is not None:
            d_f = float(np.linalg.norm(prev_feat_vec) * np.linalg.norm(feat_vec))
            feat_cos = round(float(np.dot(prev_feat_vec, feat_vec) / d_f), 4) if d_f > 1e-12 else 0.0

        prev_ev_vec = ev_vec.copy()
        prev_feat_vec = feat_vec.copy()

        stages_out.append({
            "stage": f"{int(round(ratio * 100))}%",
            "completion_ratio": float(ratio),
            "prefix_length": exp["prefix_length"],
            "observed_sequence_pattern": exp["observed_sequence_pattern"],
            "hybrid_probability": exp["hybrid_probability"],
            "easp_net_probability": exp["easp_net_probability"],
            "lightgbm_probability": exp["lightgbm_probability"],
            "easp_net_logit_delta_weighted": exp["component_contributions"]["easp_net_logit_delta_weighted"],
            "lightgbm_logit_delta_weighted": exp["component_contributions"]["lightgbm_logit_delta_weighted"],
            "easp_net_prob_shapley": exp["component_contributions"]["easp_net_prob_shapley"],
            "lightgbm_prob_shapley": exp["component_contributions"]["lightgbm_prob_shapley"],
            "event_stream_logit_sum": exp["component_contributions"]["hybrid_event_stream_logit_sum"],
            "tabular_stream_logit_sum": exp["component_contributions"]["hybrid_tabular_stream_logit_sum"],
            "positive_event_sum": round(float(ev_vec[ev_vec > 0].sum()), 6),
            "negative_event_sum": round(float(ev_vec[ev_vec < 0].sum()), 6),
            "shared_prefix_event_cosine_vs_prev": ev_cos,
            "feature_attribution_cosine_vs_prev": feat_cos,
            "completeness_logit_error": exp["completeness"]["hybrid_logit_completeness_abs_error"],
            "most_influential_events": exp["most_influential_events"][:3],
            "top_positive_features": exp["top_positive_features"][:4],
            "top_negative_features": exp["top_negative_features"][:3],
            "events": exp["events"],
        })

    return {
        "model_identifier": explainer.model_identifier,
        "session_id": str(session_id),
        "true_target": int(true_target),
        "baseline_type": baseline_type,
        "n_steps": int(n_steps),
        "stages": stages_out,
    }


def analyze_global_hybrid_explanations(
    explainer: HybridEASP_LGBMExplainer,
    samples: list[dict[str, Any]],
    n_steps: int = 50,
    baseline_type: str = "train_reference",
) -> dict[str, Any]:
    """Aggregate global hybrid feature, event-type, sequence-vs-tabular & component metrics across val samples."""
    if not samples:
        raise ValueError("Need at least one validation sample for global hybrid analysis.")

    d_feat = explainer.n_features
    feat_abs_hyb = np.zeros(d_feat, dtype=np.float64)
    feat_abs_easp = np.zeros(d_feat, dtype=np.float64)
    feat_abs_lgbm = np.zeros(d_feat, dtype=np.float64)
    feat_signed_hyb = np.zeros(d_feat, dtype=np.float64)

    event_type_stats: dict[str, list[float]] = {}
    stage_buckets: dict[str, list[dict[str, float]]] = {}
    seq_abs_shares: list[float] = []
    tab_abs_shares: list[float] = []
    easp_comp_abs: list[float] = []
    lgbm_comp_abs: list[float] = []
    gate_seq_weights: list[float] = []
    completeness_errs: list[float] = []
    prob_recon_errs: list[float] = []

    for item in samples:
        exp = explainer.explain_hybrid_prediction(
            sequence_sample=item["sequence_sample"],
            tabular_unscaled=item["tabular_unscaled"],
            n_steps=n_steps,
            baseline_type=baseline_type,
            top_k=5,
        )
        rv = exp["raw_vectors"]
        feat_abs_hyb += np.abs(rv["hybrid_feature_attributions"])
        feat_abs_easp += np.abs(rv["easp_weighted_feature_attributions"])
        feat_abs_lgbm += np.abs(rv["lgbm_weighted_feature_attributions"])
        feat_signed_hyb += rv["hybrid_feature_attributions"]

        for ev in exp["events"]:
            etype = ev["event_type"]
            event_type_stats.setdefault(etype, []).append(float(ev["hybrid_attribution"]))

        s_ev = float(np.sum(np.abs(rv["hybrid_event_attributions"])))
        s_tb = float(np.sum(np.abs(rv["hybrid_feature_attributions"])))
        denom = max(1e-12, s_ev + s_tb)
        seq_abs_shares.append(s_ev / denom)
        tab_abs_shares.append(s_tb / denom)

        cc = exp["component_contributions"]
        ce = abs(cc["easp_net_logit_delta_weighted"])
        cl = abs(cc["lightgbm_logit_delta_weighted"])
        cd = max(1e-12, ce + cl)
        easp_comp_abs.append(ce / cd)
        lgbm_comp_abs.append(cl / cd)
        gate_seq_weights.append(float(exp["fusion_info"]["easp_adaptive_gate_seq_weight"]))

        completeness_errs.append(float(exp["completeness"]["hybrid_logit_completeness_abs_error"]))
        prob_recon_errs.append(float(exp["completeness"]["hybrid_prob_reconstruction_error"]))

        st = str(item.get("stage", f"k={exp['prefix_length']}"))
        stage_buckets.setdefault(st, []).append({
            "hybrid_prob": exp["hybrid_probability"],
            "easp_prob": exp["easp_net_probability"],
            "lgbm_prob": exp["lightgbm_probability"],
            "seq_share": s_ev / denom,
            "easp_comp_share": ce / cd,
            "lgbm_comp_share": cl / cd,
        })

    n = float(len(samples))
    mean_abs_hyb = feat_abs_hyb / n
    mean_abs_easp = feat_abs_easp / n
    mean_abs_lgbm = feat_abs_lgbm / n
    mean_signed_hyb = feat_signed_hyb / n

    global_features = [
        {
            "feature": explainer.feature_names[j],
            "mean_abs_hybrid_attr": round(float(mean_abs_hyb[j]), 6),
            "mean_abs_easp_weighted": round(float(mean_abs_easp[j]), 6),
            "mean_abs_lgbm_weighted": round(float(mean_abs_lgbm[j]), 6),
            "mean_signed_hybrid_attr": round(float(mean_signed_hyb[j]), 6),
        }
        for j in range(d_feat)
    ]
    global_features.sort(key=lambda d: d["mean_abs_hybrid_attr"], reverse=True)

    event_summary = []
    for etype, vals in sorted(event_type_stats.items()):
        arr = np.asarray(vals, dtype=np.float64)
        event_summary.append({
            "event_type": etype,
            "count": int(len(arr)),
            "mean_signed_hybrid_attr": round(float(arr.mean()), 6),
            "mean_abs_hybrid_attr": round(float(np.abs(arr).mean()), 6),
            "positive_fraction": round(float((arr > 0).mean()), 4),
        })

    stage_summary = {}
    for st, rows in sorted(stage_buckets.items()):
        stage_summary[st] = {
            "count": len(rows),
            "mean_hybrid_prob": round(float(np.mean([r["hybrid_prob"] for r in rows])), 5),
            "mean_easp_prob": round(float(np.mean([r["easp_prob"] for r in rows])), 5),
            "mean_lgbm_prob": round(float(np.mean([r["lgbm_prob"] for r in rows])), 5),
            "mean_seq_stream_abs_share": round(float(np.mean([r["seq_share"] for r in rows])), 4),
            "mean_easp_component_logit_share": round(float(np.mean([r["easp_comp_share"] for r in rows])), 4),
            "mean_lgbm_component_logit_share": round(float(np.mean([r["lgbm_comp_share"] for r in rows])), 4),
        }

    return {
        "model_identifier": explainer.model_identifier,
        "explanation_scope": HYBRID_SCOPE_LABEL,
        "validation_split_only": True,
        "n_validation_samples": len(samples),
        "n_steps": int(n_steps),
        "baseline_type": baseline_type,
        "top_global_features": global_features[:20],
        "all_global_features": global_features,
        "event_type_summary": event_summary,
        "sequence_vs_tabular_balance": {
            "mean_hybrid_event_stream_abs_share": round(float(np.mean(seq_abs_shares)), 4),
            "mean_hybrid_tabular_stream_abs_share": round(float(np.mean(tab_abs_shares)), 4),
            "mean_easp_internal_gate_seq_weight": round(float(np.mean(gate_seq_weights)), 4),
        },
        "component_contribution_patterns": {
            "mean_easp_component_logit_delta_abs_share": round(float(np.mean(easp_comp_abs)), 4),
            "mean_lgbm_component_logit_delta_abs_share": round(float(np.mean(lgbm_comp_abs)), 4),
            "configured_fusion_weights": {"easp_net": explainer.w_easp, "lightgbm": explainer.w_lgbm},
        },
        "stage_stability": stage_summary,
        "validation_completeness": {
            "mean_hybrid_logit_abs_error": float(np.mean(completeness_errs)),
            "max_hybrid_logit_abs_error": float(np.max(completeness_errs)),
            "max_hybrid_prob_recon_error": float(np.max(prob_recon_errs)),
        },
    }
