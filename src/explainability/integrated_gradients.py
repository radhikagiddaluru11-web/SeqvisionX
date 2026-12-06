"""Phase 2: Integrated Gradients (IG) Engine for Trained EASP-Net & EASPNetV2 Models."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.explainability.shap_explainer import load_feature_schema
from src.feature_engineering.feature_validation import ALL_FEATURE_COLS
from src.models.easp_net import EASPNet
from src.optimization.optimized_models import EASPNetV2


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EASP_V2_CKPT = PROJECT_ROOT / "checkpoints" / "optimization" / "opt_easp_net_v2.pt"
DEFAULT_EASP_V2_SCHEMA = PROJECT_ROOT / "checkpoints" / "optimization" / "feature_schema_v2.json"
DEFAULT_VOCAB_PATH = PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json"
DEFAULT_TRAIN_V2_SCALED = PROJECT_ROOT / "datasets" / "processed" / "features_v2" / "train_features_v2_scaled.parquet"
DEFAULT_TRAIN_PREFIXES = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes" / "train_prefixes.parquet"

EASP_IG_LIMITATION_NOTE = (
    "EASP-Net Integrated Gradients attributions quantify sensitivity of this neural-tree model's "
    "output along a baseline-to-input straight-line path in embedding and scaled tabular space; "
    "they reflect learned statistical associations rather than causal purchase triggers and are "
    "conditional on the chosen reference baseline."
)


def load_easp_checkpoint(
    checkpoint_path: Path | str = DEFAULT_EASP_V2_CKPT,
    schema_path: Path | str | None = None,
    vocab_path: Path | str = DEFAULT_VOCAB_PATH,
    model_identifier: str | None = None,
) -> dict[str, Any]:
    """Safely load any trained EASP-Net or EASPNetV2 checkpoint without modifying weights."""
    p = Path(checkpoint_path)
    name_low = p.name.lower()
    if any(name_low.endswith(s) for s in (".tmp", ".part", ".partial", ".lock")) or name_low.startswith("._"):
        raise ValueError(f"Refusing partial/temporary checkpoint file: {p}")
    if not p.exists() or p.stat().st_size == 0:
        raise FileNotFoundError(f"EASP-Net checkpoint missing or empty: {p}")

    vocabs = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}
    inv_vocabs = {k: {int(idx): tok for tok, idx in v.items()} for k, v in vocabs.items()}

    ck = torch.load(p, map_location="cpu", weights_only=True)
    state = ck["state_dict"] if "state_dict" in ck else ck

    # Detect EASPNetV2 vs original EASPNet cleanly from checkpoint keys
    is_v2 = "direct_linear.weight" in state
    if "feat_cols" in ck and len(ck["feat_cols"]) > 0:
        feat_cols = [str(c) for c in ck["feat_cols"]]
    elif schema_path is not None:
        feat_cols = load_feature_schema(schema_path)
    elif is_v2:
        feat_cols = load_feature_schema(DEFAULT_EASP_V2_SCHEMA)
    else:
        feat_cols = list(ALL_FEATURE_COLS)

    if "completion_ratio" in feat_cols:
        raise ValueError("Forbidden leakage feature completion_ratio found in EASP-Net schema.")

    if is_v2:
        d_model = int(state["seq_encoder.proj.0.weight"].shape[0])
        hidden_dim = int(state["rnn.weight_hh_l0"].shape[1])
        bottleneck_dim = int(state["bottleneck.0.weight"].shape[0])
        num_trees, _, _ = state["tree_head.node_weights"].shape
        tree_depth = int(round(np.log2(state["tree_head.leaf_logits"].shape[1])))
        model: nn.Module = EASPNetV2(
            vocab_sizes=vocab_sizes,
            tabular_dim=len(feat_cols),
            d_model=d_model,
            hidden_dim=hidden_dim,
            num_layers=1,
            dropout=0.20,
            max_seq_len=50,
            bottleneck_dim=bottleneck_dim,
            num_trees=int(num_trees),
            tree_depth=tree_depth,
            use_tree_head=True,
            tree_residual_weight=0.5,
        )
        best_tau = float(ck.get("best_tau", 0.35))
    else:
        cfg = ck.get("config", {})
        ncfg = cfg.get("neural", {})
        ecfg = cfg.get("easp_net", {})
        model = EASPNet(
            vocab_sizes=vocab_sizes,
            tabular_dim=int(ck.get("tabular_dim", len(feat_cols))),
            d_model=int(ncfg.get("d_model", 48)),
            hidden_dim=int(ncfg.get("hidden_dim", 48)),
            num_layers=int(ncfg.get("num_layers", 1)),
            dropout=float(ncfg.get("dropout", 0.15)),
            max_seq_len=int(ncfg.get("max_seq_len", 50)),
            bottleneck_dim=int(ecfg.get("bottleneck_dim", 16)),
            num_trees=int(ecfg.get("num_trees", 4)),
            tree_depth=int(ecfg.get("tree_depth", 3)),
            backbone_type="gru",
        )
        best_tau = float(ck.get("train_info", {}).get("best_tau", ecfg.get("tau_end", 0.35)))

    model.load_state_dict(state)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    return {
        "model": model,
        "model_identifier": model_identifier or p.stem,
        "architecture": "EASPNetV2" if is_v2 else "EASPNet",
        "feature_names": feat_cols,
        "best_tau": best_tau,
        "vocabs": vocabs,
        "inv_vocabs": inv_vocabs,
    }


def compute_training_reference_stats(
    feat_cols: list[str],
    train_scaled_path: Path | str = DEFAULT_TRAIN_V2_SCALED,
    train_prefixes_path: Path | str = DEFAULT_TRAIN_PREFIXES,
    sample_n: int = 20000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute strictly train-split reference statistics for IG baselines (zero val/test touching)."""
    rng = np.random.default_rng(seed)
    fdf = pd.read_parquet(train_scaled_path, columns=feat_cols)
    idx = rng.choice(len(fdf), size=min(sample_n, len(fdf)), replace=False)
    arr = fdf.iloc[idx].to_numpy(dtype=np.float32)

    pdf = pd.read_parquet(
        train_prefixes_path,
        columns=["seq_prices", "seq_is_zero_price", "seq_inter_event_sec", "seq_prod_cum_freq"],
    ).iloc[idx]
    pr_vals, dt_vals, pf_vals = [], [], []
    for p_l, zp_l, dt_l, pf_l in zip(
        pdf["seq_prices"], pdf["seq_is_zero_price"], pdf["seq_inter_event_sec"], pdf["seq_prod_cum_freq"]
    ):
        pr_vals.extend(np.log1p(np.maximum(0.0, p_l)).tolist())
        dt_vals.extend(np.log1p(np.maximum(0.0, dt_l)).tolist())
        pf_vals.extend(np.log1p(np.maximum(0.0, pf_l)).tolist())

    return {
        "tabular_median": np.median(arr, axis=0).astype(np.float32),
        "tabular_mean": np.mean(arr, axis=0).astype(np.float32),
        "cont_median": np.array(
            [
                float(np.median(pr_vals)),
                0.0,
                float(np.median(dt_vals)),
                float(np.median(pf_vals)),
            ],
            dtype=np.float32,
        ),
    }


@contextmanager
def _embedding_override_hooks(
    seq_encoder: nn.Module,
    overrides: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
):
    """Non-invasively substitute interpolated embedding tensors during exact EASP-Net forward passes."""
    e_ev, e_c1, e_c2, e_br = overrides
    handles = [
        seq_encoder.emb_event.register_forward_hook(lambda _m, _i, _o: e_ev),
        seq_encoder.emb_cat1.register_forward_hook(lambda _m, _i, _o: e_c1),
        seq_encoder.emb_cat2.register_forward_hook(lambda _m, _i, _o: e_c2),
        seq_encoder.emb_brand.register_forward_hook(lambda _m, _i, _o: e_br),
    ]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class IntegratedGradientsEASPExplainer:
    """Exact Gauss-Legendre Integrated Gradients over EASP-Net event embeddings, step kinematics & tabular features."""

    SUPPORTED_BASELINES = ("zero", "padding_aware_median", "train_reference")

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_EASP_V2_CKPT,
        schema_path: Path | str | None = None,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        train_stats: dict[str, Any] | None = None,
        model_identifier: str | None = None,
    ) -> None:
        bundle = load_easp_checkpoint(
            checkpoint_path=checkpoint_path,
            schema_path=schema_path,
            vocab_path=vocab_path,
            model_identifier=model_identifier,
        )
        self.model: nn.Module = bundle["model"]
        self.model_identifier: str = bundle["model_identifier"]
        self.architecture: str = bundle["architecture"]
        self.feature_names: list[str] = bundle["feature_names"]
        self.best_tau: float = float(bundle["best_tau"])
        self.vocabs: dict[str, dict[str, int]] = bundle["vocabs"]
        self.inv_vocabs: dict[str, dict[int, str]] = bundle["inv_vocabs"]
        self.train_stats = train_stats

    def _validate_sample(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        required = (
            "event_ids", "cat1_ids", "cat2_ids", "brand_ids",
            "cont_feats", "mask", "tabular", "prefix_len",
        )
        for k in required:
            if k not in sample:
                raise ValueError(f"Missing required EASP-Net input tensor key: '{k}'")

        out: dict[str, torch.Tensor] = {}
        for k in required:
            t = sample[k].detach().cpu()
            if k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids", "mask"):
                if t.ndim == 1:
                    t = t.unsqueeze(0)
            elif k == "cont_feats":
                if t.ndim == 2:
                    t = t.unsqueeze(0)
            elif k == "tabular":
                if t.ndim == 1:
                    t = t.unsqueeze(0)
            elif k == "prefix_len":
                if t.ndim == 0:
                    t = t.unsqueeze(0)
            if torch.is_floating_point(t) and (torch.isnan(t).any() or torch.isinf(t).any()):
                raise ValueError(f"Input tensor '{k}' contains NaN or Inf values.")
            out[k] = t

        B, L = out["event_ids"].shape
        if B != 1:
            raise ValueError(f"Integrated Gradients single-sample API expects batch size 1, got {B}.")
        if out["tabular"].shape[1] != len(self.feature_names):
            raise ValueError(
                f"Tabular dimension mismatch: got {out['tabular'].shape[1]}, expected {len(self.feature_names)}."
            )
        if out["cont_feats"].shape[:2] != (1, L) or out["cont_feats"].shape[2] != 4:
            raise ValueError(f"Invalid cont_feats shape: {tuple(out['cont_feats'].shape)}")
        if out["mask"].shape != (1, L) or int(out["mask"].sum().item()) <= 0:
            raise ValueError("Mask shape invalid or sequence has 0 valid events.")
        return out

    def _build_baselines(
        self,
        s: dict[str, torch.Tensor],
        x_ev: torch.Tensor,
        x_c1: torch.Tensor,
        x_c2: torch.Tensor,
        x_br: torch.Tensor,
        baseline_type: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if baseline_type not in self.SUPPORTED_BASELINES:
            raise ValueError(f"Unknown baseline_type '{baseline_type}'. Choose from {self.SUPPORTED_BASELINES}.")

        mask = s["mask"]  # [1, L] bool
        mask_f = mask.unsqueeze(-1).float()  # [1, L, 1]

        # Categorical embeddings: padding_idx=0 is identically 0 across all baseline options
        b_ev = torch.zeros_like(x_ev)
        b_c1 = torch.zeros_like(x_c1)
        b_c2 = torch.zeros_like(x_c2)
        b_br = torch.zeros_like(x_br)

        if baseline_type == "zero":
            b_cont = torch.zeros_like(s["cont_feats"])
            b_tab = torch.zeros_like(s["tabular"])
        elif baseline_type == "padding_aware_median":
            # RobustScaler centers training medians near 0, keeping ~mask strictly 0
            if self.train_stats is not None:
                b_tab = torch.from_numpy(self.train_stats["tabular_median"]).unsqueeze(0).clone()
            else:
                b_tab = torch.zeros_like(s["tabular"])
            b_cont = torch.zeros_like(s["cont_feats"]) * mask_f
        else:  # "train_reference"
            if self.train_stats is None:
                raise ValueError("train_stats must be provided when baseline_type='train_reference'.")
            view_idx = int(self.vocabs["event_type"].get("view", 1))
            unk_c1 = int(self.vocabs["category_l1"].get("unknown", 1))
            unk_c2 = int(self.vocabs["category_l2"].get("unknown", 1))
            unk_br = int(self.vocabs["brand"].get("unknown", 1))
            seq_enc = self.model.seq_encoder
            with torch.no_grad():
                b_ev = seq_enc.emb_event(torch.full_like(s["event_ids"], view_idx)) * mask_f
                b_c1 = seq_enc.emb_cat1(torch.full_like(s["cat1_ids"], unk_c1)) * mask_f
                b_c2 = seq_enc.emb_cat2(torch.full_like(s["cat2_ids"], unk_c2)) * mask_f
                b_br = seq_enc.emb_brand(torch.full_like(s["brand_ids"], unk_br)) * mask_f
            c_med = torch.from_numpy(self.train_stats["cont_median"]).view(1, 1, 4)
            b_cont = c_med.expand_as(s["cont_feats"]).clone() * mask_f
            b_tab = torch.from_numpy(self.train_stats["tabular_mean"]).unsqueeze(0).clone()

        return b_ev, b_c1, b_c2, b_br, b_cont, b_tab

    def attribute(
        self,
        sample: dict[str, torch.Tensor],
        n_steps: int = 50,
        baseline_type: str = "padding_aware_median",
        target_space: str = "logit",
        tau: float | None = None,
    ) -> dict[str, Any]:
        """Compute exact Gauss-Legendre Integrated Gradients for EASP-Net on CPU."""
        if n_steps < 10:
            raise ValueError("n_steps should be >= 10 for stable integration.")
        if target_space not in ("logit", "probability"):
            raise ValueError("target_space must be 'logit' or 'probability'.")

        s = self._validate_sample(sample)
        tau_val = float(self.best_tau if tau is None else tau)
        seq_enc = self.model.seq_encoder
        mask = s["mask"]

        with torch.no_grad():
            x_ev = seq_enc.emb_event(s["event_ids"]).detach()
            x_c1 = seq_enc.emb_cat1(s["cat1_ids"]).detach()
            x_c2 = seq_enc.emb_cat2(s["cat2_ids"]).detach()
            x_br = seq_enc.emb_brand(s["brand_ids"]).detach()
            x_cont = s["cont_feats"].detach().float()
            x_tab = s["tabular"].detach().float()

            b_ev, b_c1, b_c2, b_br, b_cont, b_tab = self._build_baselines(
                s, x_ev, x_c1, x_c2, x_br, baseline_type=baseline_type
            )

            # Evaluate endpoint values F(x) and F(b)
            out_x = self.model(
                s["event_ids"], s["cat1_ids"], s["cat2_ids"], s["brand_ids"],
                x_cont, mask, x_tab, s["prefix_len"], tau=tau_val,
            )
            f_x_logit = float(out_x["logits"][0].item())
            f_x_prob = float(torch.sigmoid(out_x["logits"][0]).item())
            alpha_attn = out_x["alpha"][0].cpu().numpy() if "alpha" in out_x else None
            gate_vec = out_x["gate"][0].cpu().numpy() if "gate" in out_x else None

            with _embedding_override_hooks(seq_enc, (b_ev, b_c1, b_c2, b_br)):
                out_b = self.model(
                    s["event_ids"], s["cat1_ids"], s["cat2_ids"], s["brand_ids"],
                    b_cont, mask, b_tab, s["prefix_len"], tau=tau_val,
                )
            f_b_logit = float(out_b["logits"][0].item())
            f_b_prob = float(torch.sigmoid(out_b["logits"][0]).item())

        # Gauss-Legendre quadrature nodes and weights mapped onto [0, 1]
        nodes_gl, weights_gl = np.polynomial.legendre.leggauss(int(n_steps))
        alphas = 0.5 * (nodes_gl + 1.0)
        weights = 0.5 * weights_gl

        d_ev = x_ev - b_ev
        d_c1 = x_c1 - b_c1
        d_c2 = x_c2 - b_c2
        d_br = x_br - b_br
        d_cont = x_cont - b_cont
        d_tab = x_tab - b_tab

        acc_ev = torch.zeros_like(x_ev, dtype=torch.float64)
        acc_c1 = torch.zeros_like(x_c1, dtype=torch.float64)
        acc_c2 = torch.zeros_like(x_c2, dtype=torch.float64)
        acc_br = torch.zeros_like(x_br, dtype=torch.float64)
        acc_cont = torch.zeros_like(x_cont, dtype=torch.float64)
        acc_tab = torch.zeros_like(x_tab, dtype=torch.float64)

        # Evaluate in mini-chunks along integration path to balance CPU speed & memory
        ev_id_1 = s["event_ids"]
        c1_id_1 = s["cat1_ids"]
        c2_id_1 = s["cat2_ids"]
        br_id_1 = s["brand_ids"]
        plen_1 = s["prefix_len"]

        for a_val, w_val in zip(alphas, weights):
            a_t = float(a_val)
            w_t = float(w_val)

            i_ev = (b_ev + a_t * d_ev).detach().requires_grad_(True)
            i_c1 = (b_c1 + a_t * d_c1).detach().requires_grad_(True)
            i_c2 = (b_c2 + a_t * d_c2).detach().requires_grad_(True)
            i_br = (b_br + a_t * d_br).detach().requires_grad_(True)
            i_cont = (b_cont + a_t * d_cont).detach().requires_grad_(True)
            i_tab = (b_tab + a_t * d_tab).detach().requires_grad_(True)

            with _embedding_override_hooks(seq_enc, (i_ev, i_c1, i_c2, i_br)):
                out_i = self.model(
                    ev_id_1, c1_id_1, c2_id_1, br_id_1,
                    i_cont, mask, i_tab, plen_1, tau=tau_val,
                )
            score = out_i["logits"][0] if target_space == "logit" else torch.sigmoid(out_i["logits"][0])
            grads = torch.autograd.grad(score, [i_ev, i_c1, i_c2, i_br, i_cont, i_tab])

            acc_ev += w_t * grads[0].detach().double()
            acc_c1 += w_t * grads[1].detach().double()
            acc_c2 += w_t * grads[2].detach().double()
            acc_br += w_t * grads[3].detach().double()
            acc_cont += w_t * grads[4].detach().double()
            acc_tab += w_t * grads[5].detach().double()

        ig_ev_vec = (d_ev.double() * acc_ev)[0]  # [L, 8]
        ig_c1_vec = (d_c1.double() * acc_c1)[0]  # [L, 12]
        ig_c2_vec = (d_c2.double() * acc_c2)[0]  # [L, 16]
        ig_br_vec = (d_br.double() * acc_br)[0]  # [L, 16]
        ig_cont_vec = (d_cont.double() * acc_cont)[0]  # [L, 4]
        ig_tab_vec = (d_tab.double() * acc_tab)[0].numpy()  # [D_tab]

        # Enforce exact zero on padded positions (sanity + numerical cleanliness)
        mask_1d = mask[0].numpy().astype(bool)
        ev_type_attr = ig_ev_vec.sum(dim=-1).numpy() * mask_1d
        cat1_attr = ig_c1_vec.sum(dim=-1).numpy() * mask_1d
        cat2_attr = ig_c2_vec.sum(dim=-1).numpy() * mask_1d
        brand_attr = ig_br_vec.sum(dim=-1).numpy() * mask_1d
        cont_attr = ig_cont_vec.sum(dim=-1).numpy() * mask_1d
        event_total_attr = ev_type_attr + cat1_attr + cat2_attr + brand_attr + cont_attr

        f_x = f_x_logit if target_space == "logit" else f_x_prob
        f_b = f_b_logit if target_space == "logit" else f_b_prob
        expected_delta = f_x - f_b
        attr_sum = float(event_total_attr.sum() + ig_tab_vec.sum())
        completeness_abs_error = abs(attr_sum - expected_delta)
        completeness_rel_error = completeness_abs_error / max(1e-6, abs(expected_delta))

        return {
            "model_identifier": self.model_identifier,
            "architecture": self.architecture,
            "explanation_scope": f"{self.architecture} Integrated Gradients explanation (neural sequence + tabular model only; not hybrid ensemble)",
            "target_space": target_space,
            "baseline_type": baseline_type,
            "n_steps": int(n_steps),
            "tau": tau_val,
            "k_eff": int(mask_1d.sum()),
            "predicted_logit": round(f_x_logit, 6),
            "predicted_probability": round(f_x_prob, 6),
            "baseline_logit": round(f_b_logit, 6),
            "baseline_probability": round(f_b_prob, 6),
            "expected_delta": expected_delta,
            "attribution_sum": attr_sum,
            "completeness_abs_error": float(completeness_abs_error),
            "completeness_rel_error": float(completeness_rel_error),
            "event_total_attributions": event_total_attr,
            "event_component_attributions": {
                "event_type": ev_type_attr,
                "category_l1": cat1_attr,
                "category_l2": cat2_attr,
                "brand": brand_attr,
                "continuous": cont_attr,
                "continuous_channels": ig_cont_vec.numpy() * mask_1d[:, None],
            },
            "tabular_attributions": ig_tab_vec,
            "tabular_input_values": x_tab[0].numpy(),
            "attention_weights": alpha_attn,
            "adaptive_gate_weights": gate_vec,
            "mask": mask_1d,
            "tokens": {
                "event_ids": s["event_ids"][0].numpy(),
                "cat1_ids": s["cat1_ids"][0].numpy(),
                "cat2_ids": s["cat2_ids"][0].numpy(),
                "brand_ids": s["brand_ids"][0].numpy(),
                "cont_feats": x_cont[0].numpy(),
            },
            "limitations": EASP_IG_LIMITATION_NOTE,
        }
