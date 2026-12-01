"""Inference and explainability service reusing saved Phase 4-8 pipelines."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import pandas as pd
import torch

from api.schemas.models import ClickEventIn, ExplainRequest, ExplainResponse, PredictRequest, PredictResponse
from api.services.model_registry import ModelRegistry
from src.explainability.sequence_explainer import (
    explain_easp_sequence_instance,
    generate_behavioural_counterfactual,
)
from src.explainability.shap_explainer import (
    EXPLANATION_LIMITATION_NOTE,
    classify_purchase_tier,
    compute_tree_shap_values,
    format_local_shap_explanation,
)
from src.feature_engineering.feature_validation import ALL_FEATURE_COLS, extract_prefix_feature_dict
from src.sequence_generation.prefix_generator import encode_prefix_slice


def _prepare_event_arrays(events: list[ClickEventIn]) -> dict[str, np.ndarray]:
    """Parse and sort observed events chronologically without future leakage."""
    rows = []
    for i, e in enumerate(events):
        ts_str = e.event_time.replace(" UTC", "").strip()
        ts = pd.to_datetime(ts_str, utc=True, errors="raise")
        cat_code = (e.category_code or "unknown").strip() or "unknown"
        parts = cat_code.split(".")
        cat_l1 = parts[0] if parts[0] else "unknown"
        cat_l2 = parts[1] if len(parts) > 1 and parts[1] else "unknown"
        brand = (e.brand or "unknown").strip().lower() or "unknown"
        rows.append({
            "orig_idx": i,
            "ts": ts,
            "ts_epoch": float(ts.timestamp()),
            "event_type": e.event_type,
            "product_id": int(e.product_id),
            "category_id": int(e.category_id),
            "category_l1": cat_l1,
            "category_l2": cat_l2,
            "has_cat": cat_code != "unknown",
            "brand": brand,
            "has_brand": brand != "unknown",
            "price": float(e.price),
            "is_zero_price": float(e.price) == 0.0,
        })

    rows.sort(key=lambda r: (r["ts_epoch"], r["orig_idx"]))
    epochs = np.array([r["ts_epoch"] for r in rows], dtype=np.float64)
    inter = np.zeros(len(rows), dtype=np.float64)
    if len(rows) > 1:
        inter[1:] = np.maximum(0.0, np.diff(epochs))

    return {
        "ev_types": np.array([r["event_type"] for r in rows]),
        "prod_ids": np.array([r["product_id"] for r in rows], dtype=np.int64),
        "cat_ids": np.array([r["category_id"] for r in rows], dtype=np.int64),
        "cat_l1": np.array([r["category_l1"] for r in rows]),
        "cat_l2": np.array([r["category_l2"] for r in rows]),
        "has_cat": np.array([r["has_cat"] for r in rows], dtype=bool),
        "brands": np.array([r["brand"] for r in rows]),
        "has_brand": np.array([r["has_brand"] for r in rows], dtype=bool),
        "prices": np.array([r["price"] for r in rows], dtype=np.float64),
        "zero_flags": np.array([r["is_zero_price"] for r in rows], dtype=bool),
        "ts_epochs": epochs,
        "inter_secs": inter,
        "last_ts_iso": rows[-1]["ts"].isoformat(),
    }


def _build_model_inputs(
    arrs: dict[str, np.ndarray],
    reg: ModelRegistry,
    max_seq_len: int = 50,
) -> tuple[np.ndarray, np.ndarray, dict[str, torch.Tensor]]:
    feats_dict = extract_prefix_feature_dict(
        arrs["ev_types"], arrs["prod_ids"], arrs["cat_ids"], arrs["brands"],
        arrs["prices"], arrs["zero_flags"], arrs["has_cat"], arrs["has_brand"],
        arrs["ts_epochs"], arrs["inter_secs"],
    )
    x_raw = np.array([feats_dict[c] for c in ALL_FEATURE_COLS], dtype=np.float32)
    x_scaled = np.clip(reg.scaler.transform(x_raw.reshape(1, -1)), -20.0, 20.0).astype(np.float32).squeeze(0)

    k = len(arrs["ev_types"])
    enc = encode_prefix_slice(
        arrs["ev_types"], arrs["cat_l1"], arrs["cat_l2"], arrs["brands"],
        arrs["prices"], arrs["zero_flags"], arrs["inter_secs"], arrs["prod_ids"],
        arrs["ts_epochs"], k=k, max_seq_len=max_seq_len, vocabs=reg.vocab,
    )

    L = min(k, max_seq_len)
    ev_t = torch.zeros((max_seq_len,), dtype=torch.long)
    c1_t = torch.zeros((max_seq_len,), dtype=torch.long)
    c2_t = torch.zeros((max_seq_len,), dtype=torch.long)
    br_t = torch.zeros((max_seq_len,), dtype=torch.long)
    cont_t = torch.zeros((max_seq_len, 4), dtype=torch.float32)
    mask_t = torch.zeros((max_seq_len,), dtype=torch.bool)

    ev_t[:L] = torch.tensor(enc["seq_event_ids"][-L:], dtype=torch.long)
    c1_t[:L] = torch.tensor(enc["seq_cat_l1_ids"][-L:], dtype=torch.long)
    c2_t[:L] = torch.tensor(enc["seq_cat_l2_ids"][-L:], dtype=torch.long)
    br_t[:L] = torch.tensor(enc["seq_brand_ids"][-L:], dtype=torch.long)
    mask_t[:L] = True
    cont_t[:L, 0] = torch.tensor(np.log1p(np.maximum(0.0, enc["seq_prices"][-L:])), dtype=torch.float32)
    cont_t[:L, 1] = torch.tensor(enc["seq_is_zero_price"][-L:], dtype=torch.float32)
    cont_t[:L, 2] = torch.tensor(np.log1p(np.maximum(0.0, enc["seq_inter_event_sec"][-L:])), dtype=torch.float32)
    cont_t[:L, 3] = torch.tensor(np.log1p(np.maximum(0.0, enc["seq_prod_cum_freq"][-L:])), dtype=torch.float32)

    sample_tensors = {
        "event_ids": ev_t,
        "cat1_ids": c1_t,
        "cat2_ids": c2_t,
        "brand_ids": br_t,
        "cont_feats": cont_t,
        "mask": mask_t,
        "tabular": torch.from_numpy(x_scaled.copy()),
        "prefix_len": torch.tensor(float(k), dtype=torch.float32),
    }
    return x_raw, x_scaled, sample_tensors


def run_prediction(req: PredictRequest, reg: ModelRegistry) -> PredictResponse:
    reg.load_all()
    arrs = _prepare_event_arrays(req.events)
    x_raw, x_scaled, sample_t = _build_model_inputs(arrs, reg)
    mname = req.model_name
    threshold = reg.thresholds[mname]

    if mname in reg.torch_models:
        model, tr_info = reg.torch_models[mname]
        with torch.no_grad():
            ev = sample_t["event_ids"].unsqueeze(0)
            c1 = sample_t["cat1_ids"].unsqueeze(0)
            c2 = sample_t["cat2_ids"].unsqueeze(0)
            br = sample_t["brand_ids"].unsqueeze(0)
            cont = sample_t["cont_feats"].unsqueeze(0)
            mask = sample_t["mask"].unsqueeze(0)
            if mname == "easp_net":
                tau = float(tr_info.get("best_tau", 0.35))
                out = model(ev, c1, c2, br, cont, mask, sample_t["tabular"].unsqueeze(0), sample_t["prefix_len"].unsqueeze(0), tau=tau)
            else:
                out = model(ev, c1, c2, br, cont, mask)
            prob = float(torch.sigmoid(out["logits"]).item())
    elif mname in reg.sklearn_models:
        clf = reg.sklearn_models[mname]
        xin = x_scaled if mname == "logistic_regression" else x_raw
        prob = float(clf.predict_proba(xin.reshape(1, -1))[0, 1])
    else:
        raise KeyError(f"Model checkpoint '{mname}' is not loaded.")

    cat, conf = classify_purchase_tier(prob, threshold)
    return PredictResponse(
        session_id=req.session_id,
        model_used=mname,
        predicted_probability=round(prob, 5),
        decision_threshold=round(threshold, 5),
        prediction_label=1 if prob >= threshold else 0,
        prediction_category=cat,
        prediction_confidence=conf,
        prefix_length=len(req.events),
        completion_stage_label=req.completion_stage_label,
        prediction_timestamp=arrs["last_ts_iso"],
        explanation_reference_id=f"exp_{req.session_id}_{mname}_{uuid.uuid4().hex[:8]}",
    )


def run_explanation(req: ExplainRequest, reg: ModelRegistry) -> ExplainResponse:
    reg.load_all()
    arrs = _prepare_event_arrays(req.events)
    x_raw, _, sample_t = _build_model_inputs(arrs, reg)
    mname = req.model_name
    threshold = reg.thresholds[mname]

    if mname == "easp_net":
        model, tr_info = reg.torch_models["easp_net"]
        tau = float(tr_info.get("best_tau", 0.35))
        raw_exp = explain_easp_sequence_instance(model, sample_t, ALL_FEATURE_COLS, x_raw, threshold, tau=tau)

        # Also provide LightGBM verified counterfactual as reference behavioural intervention
        cf = None
        if req.include_counterfactual and "lightgbm" in reg.sklearn_models:
            cf = generate_behavioural_counterfactual(reg.sklearn_models["lightgbm"], x_raw, ALL_FEATURE_COLS, reg.thresholds["lightgbm"])

        pos_f = [{"feature": d["feature"], "value": d["value"], "contribution": d["attribution"]} for d in raw_exp["positive_contributions"]]
        neg_f = [{"feature": d["feature"], "value": d["value"], "contribution": d["attribution"]} for d in raw_exp["negative_contributions"]]
        top_f = sorted(pos_f + neg_f, key=lambda d: abs(d["contribution"]), reverse=True)[:6]
        ev_c = [
            {
                "step": r["step"],
                "event_type": r["event_type"],
                "price": r["price"],
                "inter_event_sec": r["inter_event_sec"],
                "attention_weight": r["attention_weight"],
                "perturbation_delta_prob": r["leave_one_out_prob_delta"],
            }
            for r in raw_exp["event_contributions"]
        ]
        return ExplainResponse(
            session_id=req.session_id,
            model_used=mname,
            predicted_probability=raw_exp["predicted_probability"],
            decision_threshold=raw_exp["decision_threshold"],
            prediction_category=raw_exp["prediction_category"],
            prediction_confidence=raw_exp["prediction_confidence"],
            top_influential_features=top_f,
            positive_contributions=pos_f,
            negative_contributions=neg_f,
            event_contributions=ev_c,
            adaptive_gate_weights={
                "sequence_branch": raw_exp["mean_adaptive_gate_seq_weight"],
                "behavioural_summary_branch": raw_exp["mean_adaptive_gate_tab_weight"],
            },
            tree_decision_path=raw_exp["tree_routing_paths"],
            counterfactual=cf,
            limitations=raw_exp["limitations"],
        )

    # Tree-based models (lightgbm, xgboost, seqdt) -> exact TreeSHAP
    clf = reg.sklearn_models[mname]
    prob = float(clf.predict_proba(x_raw.reshape(1, -1))[0, 1])
    sv = compute_tree_shap_values(clf, x_raw.reshape(1, -1))[0]
    shap_exp = format_local_shap_explanation(prob, threshold, x_raw, sv, ALL_FEATURE_COLS, top_k=6)
    cf = generate_behavioural_counterfactual(clf, x_raw, ALL_FEATURE_COLS, threshold) if req.include_counterfactual else None
    tree_path = clf.explain_decision_path(x_raw) if mname == "seqdt" and hasattr(clf, "explain_decision_path") else None

    ev_c = [
        {
            "step": i + 1,
            "event_type": str(arrs["ev_types"][i]),
            "price": round(float(arrs["prices"][i]), 2),
            "inter_event_sec": round(float(arrs["inter_secs"][i]), 1),
            "attention_weight": None,
            "perturbation_delta_prob": None,
        }
        for i in range(len(arrs["ev_types"]))
    ]
    return ExplainResponse(
        session_id=req.session_id,
        model_used=mname,
        predicted_probability=shap_exp["predicted_probability"],
        decision_threshold=shap_exp["decision_threshold"],
        prediction_category=shap_exp["prediction_category"],
        prediction_confidence=shap_exp["prediction_confidence"],
        top_influential_features=[{"feature": d["feature"], "value": d["value"], "contribution": d["shap_value"]} for d in shap_exp["top_influential_features"]],
        positive_contributions=[{"feature": d["feature"], "value": d["value"], "contribution": d["shap_value"]} for d in shap_exp["positive_contributions"]],
        negative_contributions=[{"feature": d["feature"], "value": d["value"], "contribution": d["shap_value"]} for d in shap_exp["negative_contributions"]],
        event_contributions=ev_c,
        adaptive_gate_weights=None,
        tree_decision_path=tree_path,
        counterfactual=cf,
        limitations=EXPLANATION_LIMITATION_NOTE,
    )
