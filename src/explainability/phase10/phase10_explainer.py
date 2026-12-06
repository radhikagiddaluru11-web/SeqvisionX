"""Phase 12 Step 3 & Base Components: Strict V3 125-Feature Validation, TreeSHAP & EASP-NetV3 IG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from src.explainability.integrated_gradients import (
    DEFAULT_TRAIN_PREFIXES,
    DEFAULT_VOCAB_PATH,
    IntegratedGradientsEASPExplainer,
    _embedding_override_hooks,
    compute_training_reference_stats,
)
from src.explainability.shap_explainer import load_checkpoint_safely


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
P10_RESULTS_DIR = PROJECT_ROOT / "results" / "optimization" / "phase10"

DEFAULT_V3_SCHEMA = P10_CKPT_DIR / "feature_schema_v3.json"
DEFAULT_V3_SCALER = P10_CKPT_DIR / "tabular_scaler_v3.joblib"
DEFAULT_TRAIN_V3_SCALED = V3_DIR / "train_features_v3_scaled.parquet"
DEFAULT_TRAIN_V3_RAW = V3_DIR / "train_features_v3.parquet"

_PARTIAL_SUFFIXES = (".tmp", ".part", ".partial", ".lock", ".writing")


def load_v3_feature_schema(schema_path: Path | str = DEFAULT_V3_SCHEMA) -> list[str]:
    """Load exact ordered 125-feature v3 schema, enforcing non-leakage and exact count."""
    p = Path(schema_path)
    if not p.exists() or p.stat().st_size == 0:
        raise FileNotFoundError(f"V3 feature schema missing or empty: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    cols = [str(c) for c in raw.get("v3_pruned_cols", [])]
    if len(cols) != 125:
        raise ValueError(f"Expected 125 v3_pruned_cols in {p}, got {len(cols)}.")
    if "completion_ratio" in cols:
        raise ValueError("Forbidden target-leakage feature 'completion_ratio' present in v3 schema.")
    return cols


def align_and_validate_v3_features(
    X: pd.DataFrame | pd.Series | dict[str, Any] | np.ndarray,
    feature_names: list[str],
    reject_unexpected_cols: bool = True,
) -> np.ndarray:
    """Strictly validate 125-feature v3 matrix/DF/dict: reject missing, unexpected, misaligned, NaN/Inf."""
    n_expected = len(feature_names)
    if isinstance(X, dict):
        keys = list(X.keys())
        missing = [c for c in feature_names if c not in X]
        if missing:
            raise ValueError(f"Missing required v3 features ({len(missing)}): {missing[:5]}")
        if reject_unexpected_cols:
            extra = [k for k in keys if k not in feature_names]
            if extra:
                raise ValueError(f"Unexpected non-schema features passed: {extra[:5]}")
        df = pd.DataFrame([{c: X[c] for c in feature_names}])
        arr = df.to_numpy(dtype=np.float32)
    elif isinstance(X, pd.Series):
        return align_and_validate_v3_features(X.to_dict(), feature_names, reject_unexpected_cols=reject_unexpected_cols)
    elif isinstance(X, pd.DataFrame):
        missing = [c for c in feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required v3 features ({len(missing)}): {missing[:5]}")
        if reject_unexpected_cols:
            extra = [str(c) for c in X.columns if str(c) not in feature_names]
            if extra:
                raise ValueError(f"Unexpected non-schema DataFrame columns: {extra[:5]}")
        arr = X[feature_names].to_numpy(dtype=np.float32)
    else:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != n_expected:
            raise ValueError(f"Feature shape mismatch {arr.shape}; expected (*, {n_expected}) matching v3 schema.")

    if arr.shape[0] == 0:
        raise ValueError("Input must contain at least 1 sample.")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Input v3 features contain NaN or Inf values.")
    return arr


def _check_safe_file(p: Path) -> None:
    nl = p.name.lower()
    if any(nl.endswith(s) for s in _PARTIAL_SUFFIXES) or nl.startswith("._"):
        raise ValueError(f"Refusing partial/temporary checkpoint file: {p}")
    if not p.exists() or p.stat().st_size == 0:
        raise FileNotFoundError(f"Checkpoint file missing or empty: {p}")


def _extract_shap_matrix(sv: Any) -> np.ndarray:
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=np.float64)
    arr = np.asarray(sv, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        return arr[:, :, 1]
    return arr


def _extract_expected_scalar(ev: Any) -> float:
    arr = np.atleast_1d(np.asarray(ev, dtype=np.float64)).ravel()
    return float(arr[1] if len(arr) > 1 else arr[0])


class Phase10ArtifactBundle:
    """Shared validated loader & explainability primitives for all Phase 10 v3 models."""

    def __init__(
        self,
        ckpt_dir: Path | str = P10_CKPT_DIR,
        results_dir: Path | str = P10_RESULTS_DIR,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        train_stats: dict[str, Any] | None = None,
        prob_bg_X: np.ndarray | None = None,
        train_mean_log1p_k: float | None = None,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.results_dir = Path(results_dir)
        self.feature_names = load_v3_feature_schema(self.ckpt_dir / "feature_schema_v3.json")
        self.n_features = len(self.feature_names)

        # Scaler v3
        scaler_p = self.ckpt_dir / "tabular_scaler_v3.joblib"
        _check_safe_file(scaler_p)
        self.scaler_v3 = joblib.load(scaler_p)
        if int(getattr(self.scaler_v3, "n_features_in_", len(self.scaler_v3.center_))) != self.n_features:
            raise ValueError("Incompatible tabular_scaler_v3 dimension for 125-feature v3 schema.")

        # Base tree checkpoints
        self.lgbm_v3 = load_checkpoint_safely(self.ckpt_dir / "p10_lgbm_v3.joblib", expected_n_features=self.n_features)
        self.xgb_v3 = load_checkpoint_safely(self.ckpt_dir / "p10_xgb_v3.joblib", expected_n_features=self.n_features)

        pref_p = self.ckpt_dir / "p10_lgb_prefix_specific_v3.joblib"
        _check_safe_file(pref_p)
        self.prefix_lgb_v3: dict[str, Any] = joblib.load(pref_p)
        for st, clf in self.prefix_lgb_v3.items():
            if int(getattr(clf, "n_features_in_", self.n_features)) != self.n_features:
                raise ValueError(f"Prefix model '{st}' dimension mismatch.")

        # Meta-learners
        lr_p = self.ckpt_dir / "p10_meta_stacker_lr.joblib"
        lgb_m_p = self.ckpt_dir / "p10_meta_stacker_lgb.joblib"
        _check_safe_file(lr_p)
        _check_safe_file(lgb_m_p)
        self.meta_lr = joblib.load(lr_p)
        self.meta_lgb = joblib.load(lgb_m_p)

        # Thresholds strictly selected on val
        fin_p = self.results_dir / "phase10_final_results.json"
        if fin_p.exists():
            self.val_thresholds = json.loads(fin_p.read_text(encoding="utf-8")).get("val_thresholds", {})
        else:
            self.val_thresholds = {}

        # EASPNetV3 IG explainer + train reference stats
        if train_stats is None and DEFAULT_TRAIN_V3_SCALED.exists() and DEFAULT_TRAIN_PREFIXES.exists():
            train_stats = compute_training_reference_stats(
                self.feature_names,
                train_scaled_path=DEFAULT_TRAIN_V3_SCALED,
                train_prefixes_path=DEFAULT_TRAIN_PREFIXES,
                sample_n=12000,
                seed=42,
            )

        self.easp_ig = IntegratedGradientsEASPExplainer(
            checkpoint_path=self.ckpt_dir / "p10_easp_net_v3.pt",
            schema_path=self.ckpt_dir / "feature_schema_v3.json",
            vocab_path=vocab_path,
            train_stats=train_stats,
            model_identifier="easp_v3",
        )
        if self.easp_ig.feature_names != self.feature_names:
            raise ValueError("EASPNetV3 schema does not match v3_pruned_cols exactly.")

        # TreeSHAP raw margin explainers (exact for linear logit stacking)
        self.sh_lgbm_raw = shap.TreeExplainer(self.lgbm_v3)
        self.phi0_lgbm_raw = _extract_expected_scalar(self.sh_lgbm_raw.expected_value)

        # Slice XGBoost booster to exact active best_iteration trees used at inference
        best_it_xgb = getattr(self.xgb_v3, "best_iteration", None)
        xgb_active = (
            self.xgb_v3.get_booster()[: int(best_it_xgb) + 1]
            if best_it_xgb is not None and hasattr(self.xgb_v3, "get_booster")
            else self.xgb_v3
        )
        self.sh_xgb_raw = shap.TreeExplainer(xgb_active)
        # TreeExplainer(xgb_booster) finalizes/re-centers expected_value on first shap_values() call
        _ = self.sh_xgb_raw.shap_values(np.zeros((1, self.n_features), dtype=np.float32))
        self.phi0_xgb_raw = _extract_expected_scalar(self.sh_xgb_raw.expected_value)

        self.sh_pref_raw = {st: shap.TreeExplainer(clf) for st, clf in self.prefix_lgb_v3.items()}
        self.phi0_pref_raw = {st: _extract_expected_scalar(ex.expected_value) for st, ex in self.sh_pref_raw.items()}

        self.sh_meta_lgb_raw = shap.TreeExplainer(self.meta_lgb)
        self.phi0_meta_lgb_raw = _extract_expected_scalar(self.sh_meta_lgb_raw.expected_value)

        # Interventional probability-space TreeSHAP explainers (for probability-weighted ens_easp_lgb_xgb)
        if prob_bg_X is None and DEFAULT_TRAIN_V3_RAW.exists():
            rng = np.random.default_rng(42)
            tr_raw = pd.read_parquet(DEFAULT_TRAIN_V3_RAW, columns=self.feature_names)
            pick = np.sort(rng.choice(len(tr_raw), size=min(50, len(tr_raw)), replace=False))
            prob_bg_X = tr_raw.iloc[pick][self.feature_names].to_numpy(dtype=np.float32)

        if prob_bg_X is not None:
            self.prob_bg_X = align_and_validate_v3_features(prob_bg_X, self.feature_names, reject_unexpected_cols=False)
            self.sh_lgbm_prob = shap.TreeExplainer(
                self.lgbm_v3, data=self.prob_bg_X, feature_perturbation="interventional", model_output="probability"
            )
            self.p0_lgbm_prob = _extract_expected_scalar(self.sh_lgbm_prob.expected_value)

            self.sh_xgb_prob = shap.TreeExplainer(
                self.xgb_v3, data=self.prob_bg_X, feature_perturbation="interventional", model_output="probability"
            )
            self.p0_xgb_prob = _extract_expected_scalar(self.sh_xgb_prob.expected_value)
        else:
            self.prob_bg_X = None
            self.sh_lgbm_prob = None
            self.p0_lgbm_prob = 0.0
            self.sh_xgb_prob = None
            self.p0_xgb_prob = 0.0

        # Train reference mean log1p(k) for stacker length context meta-feature
        if train_mean_log1p_k is not None:
            self.mean_log1p_k = float(train_mean_log1p_k)
        elif DEFAULT_TRAIN_V3_RAW.exists():
            nk = pd.read_parquet(DEFAULT_TRAIN_V3_RAW, columns=["n_events_prefix"])["n_events_prefix"].to_numpy(dtype=np.float32)
            self.mean_log1p_k = float(np.mean(np.log1p(nk)))
        else:
            self.mean_log1p_k = float(np.log1p(5.0))

    def scale_tabular_v3(self, X_raw: np.ndarray) -> np.ndarray:
        """Transform unscaled [N, 125] float32 into RobustScaler [-20, 20]-clipped float32."""
        return np.clip(self.scaler_v3.transform(X_raw.astype(np.float32)), -20.0, 20.0).astype(np.float32)

    def prepare_causal_sequences(
        self,
        seq_dict: dict[str, torch.Tensor],
        X_raw: np.ndarray,
        prefix_lens: np.ndarray | None = None,
    ) -> dict[str, torch.Tensor]:
        """Validate sequence tensors, align scaled tabular features, and enforce strict 0..k-1 masking."""
        required = ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "cont_feats", "mask")
        for key in required:
            if key not in seq_dict:
                raise ValueError(f"Missing required EASP-Net v3 sequence key: '{key}'")

        out: dict[str, torch.Tensor] = {}
        for key in required:
            val = seq_dict[key]
            t = val.detach().cpu().clone() if isinstance(val, torch.Tensor) else torch.as_tensor(val).clone()
            if key == "cont_feats" and t.ndim == 2:
                t = t.unsqueeze(0)
            elif key != "cont_feats" and t.ndim == 1:
                t = t.unsqueeze(0)
            if torch.is_floating_point(t) and (torch.isnan(t).any() or torch.isinf(t).any()):
                raise ValueError(f"Sequence tensor '{key}' contains NaN or Inf values.")
            out[key] = t

        N, L = out["event_ids"].shape
        if len(X_raw) != N:
            raise ValueError(f"Batch mismatch: sequence N={N} vs tabular N={len(X_raw)}.")

        mask_b = out["mask"].bool()
        if prefix_lens is not None:
            pl_arr = np.asarray(prefix_lens, dtype=int).ravel()
            if len(pl_arr) != N:
                raise ValueError("prefix_lens length mismatch.")
            for i in range(N):
                k_req = int(pl_arr[i])
                k_mk = int(mask_b[i].sum().item())
                if k_req <= 0 or k_req > L or k_req > k_mk:
                    raise ValueError(f"Invalid prefix_len={k_req} for observed mask length={k_mk}.")
                if k_req < k_mk:
                    for tk in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids"):
                        out[tk][i, k_req:] = 0
                    out["cont_feats"][i, k_req:, :] = 0.0
                    mask_b[i, k_req:] = False
        else:
            pl_arr = mask_b.sum(dim=1).numpy().astype(int)
            if np.any(pl_arr <= 0):
                raise ValueError("Sequences must contain at least 1 observed event.")

        X_sc = self.scale_tabular_v3(X_raw)
        out["mask"] = mask_b
        out["tabular"] = torch.from_numpy(X_sc)
        out["prefix_len"] = torch.from_numpy(pl_arr.astype(np.float32))
        return out

    def batched_easp_ig(
        self,
        tensors: dict[str, torch.Tensor],
        n_steps: int = 50,
        baseline_type: str = "train_reference",
        target_space: str = "logit",
        batch_size: int = 128,
    ) -> dict[str, np.ndarray]:
        """Exact batched Gauss-Legendre IG for `easp_v3` on CPU in logit or probability space."""
        if baseline_type == "train_reference" and self.easp_ig.train_stats is None:
            baseline_type = "padding_aware_median"
        if baseline_type not in ("zero", "padding_aware_median", "train_reference"):
            raise ValueError(f"Unsupported IG baseline_type: {baseline_type}")
        if target_space not in ("logit", "probability"):
            raise ValueError("target_space must be 'logit' or 'probability'.")

        n, L = tensors["event_ids"].shape
        D = self.n_features
        easp = self.easp_ig
        mod = easp.model
        se = mod.seq_encoder

        nodes_gl, weights_gl = np.polynomial.legendre.leggauss(int(n_steps))
        alphas = 0.5 * (nodes_gl + 1.0)
        weights = 0.5 * weights_gl

        fx_logit = np.zeros(n, dtype=np.float64)
        fx_prob = np.zeros(n, dtype=np.float64)
        fb_logit = np.zeros(n, dtype=np.float64)
        fb_prob = np.zeros(n, dtype=np.float64)
        psi_ev = np.zeros((n, L), dtype=np.float64)
        psi_tab = np.zeros((n, D), dtype=np.float64)
        attn_all = np.zeros((n, L), dtype=np.float64)

        for s0 in range(0, n, batch_size):
            s1 = min(n, s0 + batch_size)
            ev = tensors["event_ids"][s0:s1]
            c1 = tensors["cat1_ids"][s0:s1]
            c2 = tensors["cat2_ids"][s0:s1]
            br = tensors["brand_ids"][s0:s1]
            ct = tensors["cont_feats"][s0:s1]
            mk = tensors["mask"][s0:s1]
            tb = tensors["tabular"][s0:s1]
            pl = tensors["prefix_len"][s0:s1].float()
            bsz = s1 - s0
            mask_f = mk.unsqueeze(-1).float()

            with torch.no_grad():
                x_ev = se.emb_event(ev).detach()
                x_c1 = se.emb_cat1(c1).detach()
                x_c2 = se.emb_cat2(c2).detach()
                x_br = se.emb_brand(br).detach()

                b_ev = torch.zeros_like(x_ev)
                b_c1 = torch.zeros_like(x_c1)
                b_c2 = torch.zeros_like(x_c2)
                b_br = torch.zeros_like(x_br)
                if baseline_type == "zero":
                    b_ct = torch.zeros_like(ct)
                    b_tb = torch.zeros_like(tb)
                elif baseline_type == "padding_aware_median":
                    b_ct = torch.zeros_like(ct) * mask_f
                    if easp.train_stats is not None:
                        b_tb = torch.from_numpy(easp.train_stats["tabular_median"]).unsqueeze(0).expand(bsz, -1).clone()
                    else:
                        b_tb = torch.zeros_like(tb)
                else:
                    v_i = int(easp.vocabs["event_type"].get("view", 1))
                    uc1 = int(easp.vocabs["category_l1"].get("unknown", 1))
                    uc2 = int(easp.vocabs["category_l2"].get("unknown", 1))
                    ubr = int(easp.vocabs["brand"].get("unknown", 1))
                    b_ev = se.emb_event(torch.full_like(ev, v_i)) * mask_f
                    b_c1 = se.emb_cat1(torch.full_like(c1, uc1)) * mask_f
                    b_c2 = se.emb_cat2(torch.full_like(c2, uc2)) * mask_f
                    b_br = se.emb_brand(torch.full_like(br, ubr)) * mask_f
                    b_ct = torch.from_numpy(easp.train_stats["cont_median"]).view(1, 1, 4).expand_as(ct).clone() * mask_f
                    b_tb = torch.from_numpy(easp.train_stats["tabular_mean"]).unsqueeze(0).expand(bsz, -1).clone()

                ox = mod(ev, c1, c2, br, ct, mk, tb, pl, tau=easp.best_tau)
                fx_l = ox["logits"].double().numpy()
                fx_p = torch.sigmoid(ox["logits"]).double().numpy()
                attn_all[s0:s1] = ox["alpha"].detach().double().numpy()

                with _embedding_override_hooks(se, (b_ev, b_c1, b_c2, b_br)):
                    ob = mod(ev, c1, c2, br, b_ct, mk, b_tb, pl, tau=easp.best_tau)
                fb_l = ob["logits"].double().numpy()
                fb_p = torch.sigmoid(ob["logits"]).double().numpy()

            d_ev, d_c1, d_c2, d_br = x_ev - b_ev, x_c1 - b_c1, x_c2 - b_c2, x_br - b_br
            d_ct, d_tb = ct - b_ct, tb - b_tb

            acc_ev = torch.zeros_like(x_ev, dtype=torch.float64)
            acc_c1 = torch.zeros_like(x_c1, dtype=torch.float64)
            acc_c2 = torch.zeros_like(x_c2, dtype=torch.float64)
            acc_br = torch.zeros_like(x_br, dtype=torch.float64)
            acc_ct = torch.zeros_like(ct, dtype=torch.float64)
            acc_tb = torch.zeros_like(tb, dtype=torch.float64)

            for a_val, w_val in zip(alphas, weights):
                a_t, w_t = float(a_val), float(w_val)
                i_ev = (b_ev + a_t * d_ev).detach().requires_grad_(True)
                i_c1 = (b_c1 + a_t * d_c1).detach().requires_grad_(True)
                i_c2 = (b_c2 + a_t * d_c2).detach().requires_grad_(True)
                i_br = (b_br + a_t * d_br).detach().requires_grad_(True)
                i_ct = (b_ct + a_t * d_ct).detach().requires_grad_(True)
                i_tb = (b_tb + a_t * d_tb).detach().requires_grad_(True)

                with _embedding_override_hooks(se, (i_ev, i_c1, i_c2, i_br)):
                    oi = mod(ev, c1, c2, br, i_ct, mk, i_tb, pl, tau=easp.best_tau)
                score = oi["logits"] if target_space == "logit" else torch.sigmoid(oi["logits"])
                grads = torch.autograd.grad(score.sum(), [i_ev, i_c1, i_c2, i_br, i_ct, i_tb])

                acc_ev += w_t * grads[0].detach().double()
                acc_c1 += w_t * grads[1].detach().double()
                acc_c2 += w_t * grads[2].detach().double()
                acc_br += w_t * grads[3].detach().double()
                acc_ct += w_t * grads[4].detach().double()
                acc_tb += w_t * grads[5].detach().double()

            mk_np = mk.numpy().astype(bool)
            ev_b = (
                (d_ev.double() * acc_ev).sum(dim=-1)
                + (d_c1.double() * acc_c1).sum(dim=-1)
                + (d_c2.double() * acc_c2).sum(dim=-1)
                + (d_br.double() * acc_br).sum(dim=-1)
                + (d_ct.double() * acc_ct).sum(dim=-1)
            ).numpy() * mk_np
            tb_b = (d_tb.double() * acc_tb).numpy()

            fx_logit[s0:s1] = fx_l
            fx_prob[s0:s1] = fx_p
            fb_logit[s0:s1] = fb_l
            fb_prob[s0:s1] = fb_p
            psi_ev[s0:s1] = ev_b
            psi_tab[s0:s1] = tb_b

        fx_target = fx_logit if target_space == "logit" else fx_prob
        fb_target = fb_logit if target_space == "logit" else fb_prob
        comp_err = np.abs((psi_ev.sum(axis=1) + psi_tab.sum(axis=1)) - (fx_target - fb_target))
        return {
            "fx_logit": fx_logit,
            "fx_prob": fx_prob,
            "fb_logit": fb_logit,
            "fb_prob": fb_prob,
            "psi_ev": psi_ev,
            "psi_tab": psi_tab,
            "attention_weights": attn_all,
            "ig_completeness_errors": comp_err,
        }
