"""Phase 16 Inference, Early Prefix Stage, and Model Comparison Service."""

from __future__ import annotations

import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.special import logit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from api.services.seqvisionx.calibration_service import calibration_service
from api.services.seqvisionx.dataset_service import get_dataset_dir
from api.services.seqvisionx.feature_service import compute_prefix_features_and_sequences
from api.services.seqvisionx.model_registry import (
    ModelRegistryError,
    SchemaIncompatibleError,
    phase16_registry,
)
from api.schemas.seqvisionx.prediction import EventInput
from src.models.domain_invariant.catalogue_adapter import ALL_CATALOGUE_COLS, OptionalCatalogueAdapter
from src.optimization.common import compute_ece


DEFAULT_BATCH_CHUNK = 1024


def _process_rss_mb() -> float:
    return round(float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0), 2)


def _events_to_prefix_df_and_seq(
    events: list[EventInput],
    session_id: str,
    prefix_stage: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal single-row feature & sequence DataFrames from inline EventInput list."""
    phase16_registry.ensure_initialized()
    assert phase16_registry._vocabs is not None

    rows = []
    for i, ev in enumerate(events):
        ts = pd.to_datetime(ev.event_time.replace(" UTC", "").strip(), utc=True, errors="raise")
        cc = (ev.category_code or "unknown").strip() or "unknown"
        parts = cc.split(".")
        cl1 = parts[0] if parts[0] else "unknown"
        cl2 = parts[1] if len(parts) > 1 and parts[1] else "unknown"
        br = (ev.brand or "unknown").strip().lower() or "unknown"
        pr = float(ev.price) if ev.price is not None else 0.0
        rows.append({
            "orig_idx": i,
            "ts_epoch": float(ts.timestamp()),
            "event_type": ev.event_type,
            "product_id": int(ev.product_id),
            "category_id": int(ev.category_id or 1),
            "category_l1": cl1,
            "category_l2": cl2,
            "has_cat": cc != "unknown" or (ev.category_id is not None and ev.category_id > 1),
            "brand": br,
            "has_brand": br != "unknown",
            "price": pr,
            "zero_flag": pr == 0.0,
            "has_price_val": ev.price is not None and pr > 0.0,
        })
    rows.sort(key=lambda r: (r["ts_epoch"], r["orig_idx"]))
    L_full = len(rows)
    if prefix_stage is not None:
        k = max(1, min(L_full, int(round((float(prefix_stage) / 100.0) * L_full))))
    else:
        k = L_full
    sub = rows[:k]

    feats, seq = compute_prefix_features_and_sequences(
        ev_types=np.array([r["event_type"] for r in sub]),
        prod_ids=np.array([r["product_id"] for r in sub], dtype=np.int64),
        cat_ids=np.array([r["category_id"] for r in sub], dtype=np.int64),
        cat_l1=np.array([r["category_l1"] for r in sub]),
        cat_l2=np.array([r["category_l2"] for r in sub]),
        brands=np.array([r["brand"] for r in sub]),
        prices=np.array([r["price"] for r in sub], dtype=np.float64),
        zero_flags=np.array([r["zero_flag"] for r in sub], dtype=bool),
        has_cat=np.array([r["has_cat"] for r in sub], dtype=bool),
        has_brand=np.array([r["has_brand"] for r in sub], dtype=bool),
        ts_epochs=np.array([r["ts_epoch"] for r in sub], dtype=np.float64),
        vocabs=phase16_registry._vocabs,
    )
    feats["session_id"] = session_id
    feats["prefix_stage"] = int(prefix_stage or 100)
    feats["completion_ratio"] = float(prefix_stage or 100) / 100.0
    feats["prefix_len"] = int(k)
    feats["cat_avail_flag"] = 1.0 if any(r["has_cat"] for r in sub) else 0.0
    feats["brand_avail_flag"] = 1.0 if any(r["has_brand"] for r in sub) else 0.0
    feats["price_avail_flag"] = 1.0 if any(r["has_price_val"] for r in sub) else 0.0

    seq["session_id"] = session_id
    seq["prefix_stage"] = int(prefix_stage or 100)
    return pd.DataFrame([feats]), pd.DataFrame([seq])


def _load_prepared_slice(
    dataset_id: str,
    session_ids: list[str] | None,
    prefix_stage: int | None,
    max_rows: int = 20000,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load filtered prepared features & sequences without reading excess rows into RAM."""
    ds_dir = get_dataset_dir(dataset_id)
    feat_p = ds_dir / "prepared_features.parquet"
    seq_p = ds_dir / "prepared_sequences.parquet"
    if not feat_p.exists():
        raise FileNotFoundError(
            f"Dataset '{dataset_id}' has not been prepared yet. Call POST /api/v1/seqvisionx/datasets/{dataset_id}/prepare first."
        )

    filters: list[tuple[str, str, Any]] = []
    if prefix_stage is not None:
        filters.append(("prefix_stage", "=", int(prefix_stage)))
    if session_ids:
        filters.append(("session_id", "in", [str(s) for s in session_ids]))

    df_f = pd.read_parquet(feat_p, filters=filters or None)
    if len(df_f) == 0:
        raise ValueError(f"No prepared prefix rows matched session_ids={session_ids} prefix_stage={prefix_stage}.")
    if len(df_f) > max_rows:
        df_f = df_f.iloc[:max_rows].copy()

    df_s = None
    if seq_p.exists():
        df_s = pd.read_parquet(seq_p, filters=filters or None)
        if len(df_s) > len(df_f):
            df_s = df_s.iloc[: len(df_f)].copy()
    return df_f.reset_index(drop=True), (df_s.reset_index(drop=True) if df_s is not None else None)


def _build_5stream_tensors(
    df_seq: pd.DataFrame | None,
    n_rows: int,
    x_tab_scaled: np.ndarray,
    prefix_lens: np.ndarray,
    max_seq_len: int = 50,
    easp_mod: Any = None,
) -> dict[str, torch.Tensor]:
    ev_t = torch.zeros((n_rows, max_seq_len), dtype=torch.long)
    c1_t = torch.zeros((n_rows, max_seq_len), dtype=torch.long)
    c2_t = torch.zeros((n_rows, max_seq_len), dtype=torch.long)
    br_t = torch.zeros((n_rows, max_seq_len), dtype=torch.long)
    cont_t = torch.zeros((n_rows, max_seq_len, 4), dtype=torch.float32)
    mask_t = torch.zeros((n_rows, max_seq_len), dtype=torch.bool)

    if df_seq is not None and len(df_seq) == n_rows:
        ev_l = df_seq["seq_event_ids"].tolist()
        c1_l = df_seq["seq_cat_l1_ids"].tolist() if "seq_cat_l1_ids" in df_seq.columns else None
        c2_l = df_seq["seq_cat_l2_ids"].tolist() if "seq_cat_l2_ids" in df_seq.columns else None
        br_l = df_seq["seq_brand_ids"].tolist() if "seq_brand_ids" in df_seq.columns else None
        pr_l = df_seq["seq_prices"].tolist() if "seq_prices" in df_seq.columns else None
        zp_l = df_seq["seq_is_zero_price"].tolist() if "seq_is_zero_price" in df_seq.columns else None
        dt_l = df_seq["seq_inter_event_sec"].tolist()
        pf_l = df_seq["seq_prod_cum_freq"].tolist()

        for i in range(n_rows):
            L = max(1, min(len(ev_l[i]), max_seq_len))
            ev_t[i, :L] = torch.tensor(ev_l[i][:L], dtype=torch.long)
            if c1_l is not None:
                c1_t[i, :L] = torch.tensor(c1_l[i][:L], dtype=torch.long)
            else:
                c1_t[i, :L] = 1
            if c2_l is not None:
                c2_t[i, :L] = torch.tensor(c2_l[i][:L], dtype=torch.long)
            else:
                c2_t[i, :L] = 1
            if br_l is not None:
                br_t[i, :L] = torch.tensor(br_l[i][:L], dtype=torch.long)
            else:
                br_t[i, :L] = 1
            if pr_l is not None:
                cont_t[i, :L, 0] = torch.tensor(np.log1p(np.maximum(0.0, pr_l[i][:L])), dtype=torch.float32)
            if zp_l is not None:
                cont_t[i, :L, 1] = torch.tensor(zp_l[i][:L], dtype=torch.float32)
            cont_t[i, :L, 2] = torch.tensor(np.log1p(np.maximum(0.0, dt_l[i][:L])), dtype=torch.float32)
            cont_t[i, :L, 3] = torch.tensor(np.log1p(np.maximum(0.0, pf_l[i][:L])), dtype=torch.float32)
            mask_t[i, :L] = True
    else:
        ev_t[:, 0] = 1
        c1_t[:, 0] = 1
        c2_t[:, 0] = 1
        br_t[:, 0] = 1
        mask_t[:, 0] = True

    if easp_mod is not None and hasattr(easp_mod, "seq_encoder"):
        se = easp_mod.seq_encoder
        for t, emb_name in ((ev_t, "emb_event"), (c1_t, "emb_cat1"), (c2_t, "emb_cat2"), (br_t, "emb_brand")):
            emb = getattr(se, emb_name, None)
            if emb is not None:
                n_emb = int(emb.num_embeddings)
                # Map any out-of-vocab ID >= n_emb to <UNK> (1) without touching <PAD> (0)
                t[t >= n_emb] = 1

    return {
        "event_ids": ev_t,
        "cat1_ids": c1_t,
        "cat2_ids": c2_t,
        "brand_ids": br_t,
        "cont_feats": cont_t,
        "mask": mask_t,
        "tabular": torch.from_numpy(np.array(x_tab_scaled, dtype=np.float32, copy=True)),
        "prefix_len": torch.from_numpy(np.array(prefix_lens, dtype=np.float32, copy=True)),
    }


def _build_di_tensors(df_seq: pd.DataFrame | None, df_feat: pd.DataFrame, x_behav_scaled: np.ndarray, prefix_lens: np.ndarray, max_seq_len: int = 50) -> dict[str, torch.Tensor]:
    n = len(df_feat)
    ev_t = torch.zeros((n, max_seq_len), dtype=torch.long)
    cont_t = torch.zeros((n, max_seq_len, 2), dtype=torch.float32)
    mask_t = torch.zeros((n, max_seq_len), dtype=torch.bool)

    if df_seq is not None and len(df_seq) == n:
        ev_l = df_seq["seq_event_ids"].tolist()
        dt_l = df_seq["seq_inter_event_sec"].tolist()
        pf_l = df_seq["seq_prod_cum_freq"].tolist()
        for i in range(n):
            L = max(1, min(len(ev_l[i]), max_seq_len))
            ev_t[i, :L] = torch.tensor(ev_l[i][:L], dtype=torch.long)
            cont_t[i, :L, 0] = torch.tensor(np.log1p(np.maximum(0.0, dt_l[i][:L])), dtype=torch.float32)
            cont_t[i, :L, 1] = torch.tensor(np.log1p(np.maximum(0.0, pf_l[i][:L])), dtype=torch.float32)
            mask_t[i, :L] = True
    else:
        ev_t[:, 0] = 1
        mask_t[:, 0] = True

    # Build optional catalogue slots [N, 42] and flags [N, 4] without fabricating absent modalities
    X_cat = np.zeros((n, len(ALL_CATALOGUE_COLS)), dtype=np.float32)
    flags = np.zeros((n, 4), dtype=np.float32)
    has_c = df_feat["cat_avail_flag"].to_numpy(dtype=np.float32) if "cat_avail_flag" in df_feat.columns else np.ones(n, dtype=np.float32)
    has_b = df_feat["brand_avail_flag"].to_numpy(dtype=np.float32) if "brand_avail_flag" in df_feat.columns else np.ones(n, dtype=np.float32)
    has_p = df_feat["price_avail_flag"].to_numpy(dtype=np.float32) if "price_avail_flag" in df_feat.columns else np.ones(n, dtype=np.float32)

    if all(c in df_feat.columns for c in ALL_CATALOGUE_COLS):
        # Light Robust scaling proxy consistent with normalized values (clipped to [-20, 20])
        cat_raw = np.log1p(np.maximum(0.0, df_feat[list(ALL_CATALOGUE_COLS)].to_numpy(dtype=np.float32)))
        X_cat = np.clip(cat_raw, -20.0, 20.0).astype(np.float32)
        flags[:, 0] = has_c
        flags[:, 1] = has_b
        flags[:, 2] = has_p
        flags[:, 3] = (has_c + has_b + has_p) / 3.0

    return {
        "event_ids": ev_t,
        "cont_seq_feats": cont_t,
        "mask": mask_t,
        "behav_tabular": torch.from_numpy(np.array(x_behav_scaled, dtype=np.float32, copy=True)),
        "prefix_len": torch.from_numpy(np.array(prefix_lens, dtype=np.float32, copy=True)),
        "cat_tabular": torch.from_numpy(X_cat),
        "cat_avail_flags": torch.from_numpy(flags),
    }


def _route_stage_labels(df_feat: pd.DataFrame) -> np.ndarray:
    if "prefix_stage" in df_feat.columns:
        st_num = df_feat["prefix_stage"].to_numpy(dtype=int)
    elif "completion_ratio" in df_feat.columns:
        st_num = np.round(df_feat["completion_ratio"].to_numpy(dtype=np.float64) * 100.0).astype(int)
    else:
        st_num = np.full(len(df_feat), 60, dtype=int)

    allowed = np.array([20, 40, 60, 80], dtype=int)
    out = []
    for s in st_num:
        nearest = int(allowed[int(np.argmin(np.abs(allowed - int(s))))])
        out.append(f"{nearest}%")
    return np.array(out, dtype=object)


@torch.no_grad()
def score_raw_probabilities(model_id: str, df_feat: pd.DataFrame, df_seq: pd.DataFrame | None = None) -> np.ndarray:
    """Run batch-chunked CPU inference using validated cached model bundle (zero silent fallback)."""
    bundle = phase16_registry.get_loaded_model(model_id)
    spec = bundle["spec"]
    ok, missing = phase16_registry.validate_feature_columns(model_id, df_feat.columns)
    if not ok:
        raise SchemaIncompatibleError(
            f"Input features incompatible with model '{model_id}' ({spec.feature_schema_version}): missing {len(missing)} required columns (e.g. {missing[:6]})."
        )

    cols = spec.required_features
    X_raw = df_feat[cols].to_numpy(dtype=np.float32)
    if not np.isfinite(X_raw).all():
        raise SchemaIncompatibleError(f"Non-finite (NaN/Inf) values detected in required columns for '{model_id}'.")

    plen = (
        df_feat["prefix_len"].to_numpy(dtype=np.float32)
        if "prefix_len" in df_feat.columns
        else df_feat["n_events_prefix"].to_numpy(dtype=np.float32)
    )
    n = len(df_feat)

    # Dispatch by model family & checkpoint composition
    if spec.model_family.startswith("domain_invariant"):
        adapter = bundle.get("adapter")
        X_sc = adapter.transform_scaled(df_feat) if adapter is not None else X_raw

        def _pred_di_easp() -> np.ndarray:
            mod = bundle["easp"]
            tau = float(bundle["tau"])
            dt = _build_di_tensors(df_seq, df_feat, X_sc, plen)
            out_p = np.zeros(n, dtype=np.float64)
            for s in range(0, n, DEFAULT_BATCH_CHUNK):
                e = min(n, s + DEFAULT_BATCH_CHUNK)
                res = mod(
                    dt["event_ids"][s:e], dt["cont_seq_feats"][s:e], dt["mask"][s:e],
                    dt["behav_tabular"][s:e], dt["prefix_len"][s:e],
                    dt["cat_tabular"][s:e], dt["cat_avail_flags"][s:e], tau=tau,
                )
                out_p[s:e] = torch.sigmoid(res["logits"]).cpu().numpy()
            return out_p

        if model_id in ("di_lgbm_83", "rr_di_lgbm_83", "joint_di_lgbm_83"):
            return np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
        if model_id in ("di_easp_net_83", "rees_di_easp_catalogue_adapter"):
            return _pred_di_easp()
        if model_id in ("di_stack_oof_lr_83", "rr_di_stack_oof_lr_83", "joint_stack_oof_lr_83"):
            p_lgb = np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            p_xgb = np.asarray(bundle["xgb"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            p_easp = _pred_di_easp()
            X_meta = np.column_stack([
                logit(np.clip(p_lgb, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(p_xgb, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(p_easp, 1e-6, 1.0 - 1e-6)),
                np.log1p(plen),
            ]).astype(np.float32)
            return np.asarray(bundle["stacker"].predict_proba(X_meta)[:, 1], dtype=np.float64)

    elif spec.model_family == "rees46_phase10":
        scaler = bundle.get("scaler")
        X_sc = np.clip(scaler.transform(X_raw), -20.0, 20.0).astype(np.float32) if scaler is not None else X_raw

        def _pred_p10_easp() -> np.ndarray:
            mod = bundle["easp"]
            tau = float(bundle["tau"])
            st = _build_5stream_tensors(df_seq, n, X_sc, plen, easp_mod=mod)
            out_p = np.zeros(n, dtype=np.float64)
            for s in range(0, n, DEFAULT_BATCH_CHUNK):
                e = min(n, s + DEFAULT_BATCH_CHUNK)
                res = mod(
                    st["event_ids"][s:e], st["cat1_ids"][s:e], st["cat2_ids"][s:e],
                    st["brand_ids"][s:e], st["cont_feats"][s:e], st["mask"][s:e],
                    st["tabular"][s:e], st["prefix_len"][s:e], tau=tau,
                )
                out_p[s:e] = torch.sigmoid(res["logits"]).cpu().numpy()
            return out_p

        if model_id == "lgbm_v3":
            return np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
        if model_id == "easp_v3":
            return _pred_p10_easp()
        if model_id == "ens_easp_lgb_xgb":
            pl = np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            px = np.asarray(bundle["xgb"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            pe = _pred_p10_easp()
            return 0.20 * pe + 0.40 * pl + 0.40 * px
        if model_id in ("stack_oof_lr", "stack_oof_lgb"):
            pl = np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            px = np.asarray(bundle["xgb"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            pe = _pred_p10_easp()
            stage_lbls = _route_stage_labels(df_feat)
            pp = np.zeros(n, dtype=np.float64)
            for sl in ("20%", "40%", "60%", "80%"):
                m = stage_lbls == sl
                if m.any():
                    pp[m] = bundle["prefix_lgbm"][sl].predict_proba(X_raw[m])[:, 1]
            X_meta = np.column_stack([
                logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(pp, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
                np.log1p(plen),
            ]).astype(np.float32)
            return np.asarray(bundle["stacker"].predict_proba(X_meta)[:, 1], dtype=np.float64)

    elif spec.model_family == "retailrocket_phase13":
        X_sc = np.clip(X_raw, -20.0, 20.0).astype(np.float32)

        def _pred_rr_easp() -> np.ndarray:
            mod = bundle["easp"]
            tau = float(bundle["tau"])
            st = _build_5stream_tensors(df_seq, n, X_sc, plen, easp_mod=mod)
            out_p = np.zeros(n, dtype=np.float64)
            for s in range(0, n, DEFAULT_BATCH_CHUNK):
                e = min(n, s + DEFAULT_BATCH_CHUNK)
                res = mod(
                    st["event_ids"][s:e], st["cat1_ids"][s:e], st["cat2_ids"][s:e],
                    st["brand_ids"][s:e], st["cont_feats"][s:e], st["mask"][s:e],
                    st["tabular"][s:e], st["prefix_len"][s:e], tau=tau,
                )
                out_p[s:e] = torch.sigmoid(res["logits"]).cpu().numpy()
            return out_p

        if model_id == "rr_lgbm_v3":
            return np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
        if model_id == "rr_prefix_lgbm":
            stage_lbls = _route_stage_labels(df_feat)
            pp = np.zeros(n, dtype=np.float64)
            for sl in ("20%", "40%", "60%", "80%"):
                m = stage_lbls == sl
                if m.any():
                    pp[m] = bundle["prefix_lgbm"][sl].predict_proba(X_raw[m])[:, 1]
            return pp
        if model_id == "rr_easp_net":
            return _pred_rr_easp()
        if model_id == "rr_ens_easp_lgb_xgb":
            pl = np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            px = np.asarray(bundle["xgb"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            pe = _pred_rr_easp()
            return 0.20 * pe + 0.40 * pl + 0.40 * px
        if model_id == "rr_stack_oof_lr":
            pl = np.asarray(bundle["lgbm"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            px = np.asarray(bundle["xgb"].predict_proba(X_raw)[:, 1], dtype=np.float64)
            pe = _pred_rr_easp()
            stage_lbls = _route_stage_labels(df_feat)
            pp = np.zeros(n, dtype=np.float64)
            for sl in ("20%", "40%", "60%", "80%"):
                m = stage_lbls == sl
                if m.any():
                    pp[m] = bundle["prefix_lgbm"][sl].predict_proba(X_raw[m])[:, 1]
            X_meta = np.column_stack([
                logit(np.clip(pl, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(px, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(pp, 1e-6, 1.0 - 1e-6)),
                logit(np.clip(pe, 1e-6, 1.0 - 1e-6)),
                np.log1p(plen),
            ]).astype(np.float32)
            return np.asarray(bundle["stacker"].predict_proba(X_meta)[:, 1], dtype=np.float64)

    raise ModelRegistryError(f"Inference path not configured for model_id '{model_id}'.")


def run_batch_prediction(
    request_id: str,
    model_id: str,
    dataset_id: str | None = None,
    session_ids: list[str] | None = None,
    session_id: str | None = None,
    events: list[EventInput] | None = None,
    prefix_stage: int | None = None,
    merchant_domain: str | None = None,
    calibration_method: str = "platt",
    threshold_policy: str = "val_f1_opt",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = phase16_registry.get_spec(model_id)

    if events is not None:
        df_f, df_s = _events_to_prefix_df_and_seq(events, session_id or "inline_session_1", prefix_stage)
    elif dataset_id is not None:
        sids = session_ids or ([session_id] if session_id else None)
        df_f, df_s = _load_prepared_slice(dataset_id, sids, prefix_stage)
    else:
        raise ValueError("Provide either 'dataset_id' (prepared dataset) or inline 'events'.")

    p_raw = score_raw_probabilities(model_id, df_f, df_s)
    p_cal, cal_meta = calibration_service.calibrate(
        p_raw, model_id=model_id, method=calibration_method,
        source_domain=spec.dataset_domain, target_domain=merchant_domain,
    )
    thr = float(spec.validation_thresholds.get(threshold_policy, spec.validation_thresholds["val_f1_opt"]))
    now_iso = datetime.now(timezone.utc).isoformat()
    preds_out = []
    sids_col = df_f["session_id"].astype(str).tolist()
    stages_col = df_f["prefix_stage"].astype(int).tolist() if "prefix_stage" in df_f.columns else [prefix_stage] * len(df_f)

    for i in range(len(df_f)):
        prob = float(p_cal[i])
        st_val = int(stages_col[i]) if stages_col[i] in (20, 40, 60, 80) else prefix_stage
        preds_out.append({
            "prediction_id": f"pred_{uuid.uuid4().hex[:12]}",
            "request_id": request_id,
            "session_id": sids_col[i],
            "predicted_purchase_probability": round(prob, 6),
            "uncalibrated_probability": round(float(p_raw[i]), 6),
            "predicted_class": int(prob >= thr),
            "decision_threshold": round(thr, 6),
            "threshold_policy": threshold_policy,
            "prefix_stage": st_val,
            "model_id": spec.model_id,
            "model_version": spec.model_version,
            "feature_schema_version": spec.feature_schema_version,
            "calibration_method": str(cal_meta.get("method", calibration_method)),
            "calibration_metadata": cal_meta,
            "timestamp": now_iso,
            "prediction_status": "completed",
        })

    return {
        "request_id": request_id,
        "model_id": spec.model_id,
        "model_version": spec.model_version,
        "feature_schema_version": spec.feature_schema_version,
        "calibration_method": str(cal_meta.get("method", calibration_method)),
        "decision_threshold": round(thr, 6),
        "threshold_policy": threshold_policy,
        "n_predictions": len(preds_out),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "memory_rss_mb": _process_rss_mb(),
        "predictions": preds_out,
    }


def run_early_stage_prediction(
    request_id: str,
    model_id: str,
    session_id: str,
    dataset_id: str | None = None,
    events: list[EventInput] | None = None,
    merchant_domain: str | None = None,
    calibration_method: str = "platt",
    threshold_policy: str = "val_f1_opt",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = phase16_registry.get_spec(model_id)
    thr = float(spec.validation_thresholds.get(threshold_policy, spec.validation_thresholds["val_f1_opt"]))

    if events is not None:
        dfs_f, dfs_s = [], []
        for st in (20, 40, 60, 80):
            fi, si = _events_to_prefix_df_and_seq(events, session_id, prefix_stage=st)
            dfs_f.append(fi)
            dfs_s.append(si)
        df_f = pd.concat(dfs_f, ignore_index=True)
        df_s = pd.concat(dfs_s, ignore_index=True)
    elif dataset_id is not None:
        df_f, df_s = _load_prepared_slice(dataset_id, [session_id], prefix_stage=None)
        df_f = df_f[df_f["prefix_stage"].isin([20, 40, 60, 80])].sort_values("prefix_stage").reset_index(drop=True)
        if df_s is not None and "prefix_stage" in df_s.columns:
            df_s = df_s[df_s["prefix_stage"].isin([20, 40, 60, 80])].sort_values("prefix_stage").reset_index(drop=True)
        if len(df_f) == 0:
            raise ValueError(f"No 20/40/60/80 prefix stages prepared for session '{session_id}'.")
    else:
        raise ValueError("Provide either 'dataset_id' or 'events'.")

    p_raw = score_raw_probabilities(model_id, df_f, df_s)
    p_cal, cal_meta = calibration_service.calibrate(
        p_raw, model_id=model_id, method=calibration_method,
        source_domain=spec.dataset_domain, target_domain=merchant_domain,
    )

    stage_items = []
    for i in range(len(df_f)):
        st_val = int(df_f["prefix_stage"].iloc[i])
        if st_val not in (20, 40, 60, 80):
            continue
        prob = float(p_cal[i])
        stage_items.append({
            "stage": st_val,
            "prefix_length": int(df_f["prefix_len"].iloc[i]),
            "probability": round(prob, 6),
            "uncalibrated_probability": round(float(p_raw[i]), 6),
            "predicted_class": int(prob >= thr),
        })

    return {
        "request_id": request_id,
        "session_id": session_id,
        "model_id": spec.model_id,
        "model_version": spec.model_version,
        "feature_schema_version": spec.feature_schema_version,
        "calibration_method": str(cal_meta.get("method", calibration_method)),
        "decision_threshold": round(thr, 6),
        "predictions": stage_items,
        "monotonicity_enforced": False,
        "interpretation_note": (
            "Stage probabilities are independently evaluated on [20%, 40%, 60%, 80%] causal prefixes; "
            "probabilities may legitimately rise or fall as subsequent events arrive."
        ),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_model_comparison(
    request_id: str,
    dataset_id: str,
    model_ids: list[str],
    session_ids: list[str] | None = None,
    prefix_stage: int | None = None,
    calibration_method: str = "platt",
    threshold_policy: str = "val_f1_opt",
    dataset_split_role: str = "unlabeled_inference",
) -> dict[str, Any]:
    df_f, df_s = _load_prepared_slice(dataset_id, session_ids, prefix_stage)
    has_labels = "target" in df_f.columns and df_f["target"].notna().all() and set(df_f["target"].astype(int).unique()) <= {0, 1}
    y_true = df_f["target"].to_numpy(dtype=int) if has_labels else None
    has_both_classes = bool(has_labels and y_true is not None and len(np.unique(y_true)) == 2)

    comparisons: list[dict[str, Any]] = []
    probs_by_model: dict[str, np.ndarray] = {}
    bins_by_model: dict[str, np.ndarray] = {}

    for mid in model_ids:
        t0 = time.perf_counter()
        try:
            spec = phase16_registry.get_spec(mid)
            p_raw = score_raw_probabilities(mid, df_f, df_s)
            p_cal, _ = calibration_service.calibrate(p_raw, model_id=mid, method=calibration_method, source_domain=spec.dataset_domain)
            thr = float(spec.validation_thresholds.get(threshold_policy, spec.validation_thresholds["val_f1_opt"]))
            y_hat = (p_cal >= thr).astype(int)
            probs_by_model[mid] = p_cal
            bins_by_model[mid] = y_hat

            l_metrics: dict[str, float] | None = None
            if has_labels and y_true is not None:
                l_metrics = {
                    "accuracy": round(float(accuracy_score(y_true, y_hat)), 6),
                    "precision": round(float(precision_score(y_true, y_hat, zero_division=0)), 6),
                    "recall": round(float(recall_score(y_true, y_hat, zero_division=0)), 6),
                    "f1": round(float(f1_score(y_true, y_hat, zero_division=0)), 6),
                    "brier": round(float(brier_score_loss(y_true, p_cal)), 6),
                    "ece": round(float(compute_ece(y_true, p_cal)), 6),
                }
                if has_both_classes:
                    l_metrics["pr_auc"] = round(float(average_precision_score(y_true, p_cal)), 6)
                    l_metrics["roc_auc"] = round(float(roc_auc_score(y_true, p_cal)), 6)

            comparisons.append({
                "model_id": mid,
                "model_version": spec.model_version,
                "model_family": spec.model_family,
                "compatible": True,
                "n_evaluated": int(len(df_f)),
                "calibration_method": calibration_method,
                "decision_threshold": round(thr, 6),
                "mean_predicted_probability": round(float(p_cal.mean()), 6),
                "predicted_positive_rate": round(float(y_hat.mean()), 6),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "labeled_metrics": l_metrics,
            })
        except ModelRegistryError as exc:
            comparisons.append({
                "model_id": mid,
                "model_version": "unknown",
                "model_family": "unknown",
                "compatible": False,
                "incompatibility_reason": str(exc),
                "n_evaluated": 0,
            })

    agreement: dict[str, float] | None = None
    compat_ids = list(bins_by_model.keys())
    if len(compat_ids) >= 2:
        agreement = {}
        for i in range(len(compat_ids)):
            for j in range(i + 1, len(compat_ids)):
                a, b = compat_ids[i], compat_ids[j]
                agreement[f"{a}__vs__{b}_class_agreement"] = round(float((bins_by_model[a] == bins_by_model[b]).mean()), 6)
                agreement[f"{a}__vs__{b}_mean_abs_prob_diff"] = round(float(np.abs(probs_by_model[a] - probs_by_model[b]).mean()), 6)

    return {
        "request_id": request_id,
        "dataset_id": dataset_id,
        "dataset_split_role": dataset_split_role,
        "ground_truth_labels_available": bool(has_labels),
        "prefix_stage": prefix_stage,
        "n_sessions_requested": int(df_f["session_id"].nunique()),
        "comparisons": comparisons,
        "pairwise_agreement": agreement,
        "evaluation_note": (
            f"Evaluation run on '{dataset_split_role}' partition with ground-truth labels."
            if has_labels
            else "Unlabeled inference mode: evaluation metrics omitted because no valid ground-truth labels exist."
        ),
    }
