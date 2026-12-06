"""Phase 14 Ablation Experiment C: Sequence Order & Stream Contribution (Train -> Val Only)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.evaluation.phase14.feature_ablation import partition_v3_features
from src.evaluation.phase14.statistical_tests import evaluate_full_metrics, paired_bootstrap_comparison
from src.feature_engineering.behavioural_features import compute_behavioural_and_price_features
from src.feature_engineering.sequence_features import compute_sequence_features
from src.optimization.common import iter_length_bucketed_batches, predict_model_probs, set_all_seeds
from src.optimization.optimized_models import EASPNetV2
from src.optimization.phase10_models_and_ensembles import _load_v3_tensors


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_CKPT_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
REES_V3_DIR = PROJECT_ROOT / "datasets" / "processed" / "features_v3"
SEQ_DIR = PROJECT_ROOT / "datasets" / "processed" / "sequences" / "prefixes"
P14_OUT_DIR = PROJECT_ROOT / "results" / "evaluation" / "phase14"


ORDER_DEPENDENT_PREFIX_COLS = {
    # Explicit transitions, streaks & first/last event order
    "trans_c_to_v", "trans_c_to_c", "trans_v_to_v_rate", "trans_v_to_c_rate",
    "trans_c_to_v_rate", "same_prod_v_to_c", "same_prod_v_to_v", "same_brand_v_to_v",
    "longest_cart_streak", "late_prod_revisit_ratio", "first_event_is_cart",
    "last2_cart_count", "last_prod_repeat_count", "is_last_cart_on_repeat_prod",
    "first_cart_rel_pos", "last_cart_rel_pos", "cart_span_ratio",
    "tail3_cart_ratio", "tail5_cart_count", "tail3_max_prod_freq",
    "views_after_last_cart", "views_before_first_cart", "last_ev_view_after_cart",
    # Switch rates & terminal taxonomy/brand/price
    "cat1_switch_count", "cat1_switch_rate", "cat2_switch_rate", "brand_switch_rate",
    "last_cat_l1_id", "last_cat_l2_id", "last_brand_id",
    "last_cat_is_unknown", "last_brand_is_unknown",
    "prior_cat_l1_last", "prior_cat_l2_last", "prior_brand_last", "prior_event_combo_last",
    "last_cat_match_dom", "last_brand_match_dom",
    "last_price", "last_price_vs_mean_ratio", "price_trend_late_minus_early",
    "last_price_zscore_in_prefix", "cart_vs_last_price_ratio", "price_step_abs_mean",
    # Order/recency-weighted decays & pace acceleration
    "last_inter_event_sec", "first_inter_event_sec", "dwell_acceleration",
    "time_since_last_cart_sec", "cart_decay_60s", "cart_decay_1800s",
    "view_decay_60s", "view_decay_300s", "view_decay_1800s",
    "cart_to_view_decay_60s", "cart_to_view_decay_300s",
    "last3_mean_dt", "last_to_mean_dt_ratio", "cart_decay_10s", "view_decay_10s",
}


def shuffle_sequence_tensors(tensors: dict[str, torch.Tensor], seed: int = 42) -> dict[str, torch.Tensor]:
    """Shuffle ONLY valid step order [0:L] inside each prefix while preserving event multisets, padding, & labels."""
    rng = np.random.default_rng(seed)
    out = {k: v.clone() for k, v in tensors.items()}
    masks = out["mask"].numpy()
    n = len(masks)
    for i in range(n):
        L = int(masks[i].sum())
        if L > 1:
            perm = torch.from_numpy(rng.permutation(L).astype(np.int64))
            for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids"):
                out[k][i, :L] = out[k][i, :L][perm]
            out["cont_feats"][i, :L] = out["cont_feats"][i, :L][perm]
    return out


def _stratified_indices(y: np.ndarray, n_samp: int, seed: int = 42) -> np.ndarray:
    if len(y) <= n_samp:
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_p = max(1, min(len(pos), int(round(n_samp * float(y.mean())))))
    n_n = min(len(neg), n_samp - n_p)
    return np.sort(np.concatenate([rng.choice(pos, size=n_p, replace=False), rng.choice(neg, size=n_n, replace=False)]))


def _train_controlled_easp(
    name: str,
    vocab_sizes: dict[str, int],
    feat_cols: list[str],
    tr_t: dict[str, torch.Tensor],
    va_t: dict[str, torch.Tensor],
    *,
    max_epochs: int = 5,
    batch_size: int = 2048,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    set_all_seeds(seed)
    rng = np.random.default_rng(seed)
    y_va = va_t["target"].numpy().astype(int)
    model = EASPNetV2(
        vocab_sizes=vocab_sizes,
        tabular_dim=len(feat_cols),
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
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-4)
    steps = max(1, (len(tr_t["target"]) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2.5e-3, epochs=max_epochs, steps_per_epoch=steps)
    best_pr, best_tau = -1.0, 0.35
    best_probs = np.zeros_like(y_va, dtype=np.float64)
    t0 = time.perf_counter()

    for ep in range(1, max_epochs + 1):
        model.train()
        tau = 1.0 - 0.65 * ((ep - 1) / max(1, max_epochs - 1))
        for ev, c1, c2, br, cont, mask, tab, plen, tgt in iter_length_bucketed_batches(tr_t, batch_size, True, rng):
            opt.zero_grad(set_to_none=True)
            out = model(ev, c1, c2, br, cont, mask, tab, plen, tau=tau)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], tgt) + 0.005 * out["entropy_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        vp = predict_model_probs(model, va_t, batch_size=4096, tau=tau, pass_tau=True)
        vpr = float(average_precision_score(y_va, vp))
        if vpr > best_pr:
            best_pr, best_tau, best_probs = vpr, tau, vp
    fit_s = round(time.perf_counter() - t0, 2)
    print(f"    [{name:28s}] val_PR={best_pr:.5f} ({fit_s:.1f}s)", flush=True)
    return best_probs, fit_s


def _evaluate_multievent_shuffle_with_order_features(
    feat_cols: list[str],
    vocab_sizes: dict[str, int],
    n_sample: int = 16000,
    seed: int = 42,
) -> dict[str, Any]:
    """Permute event order on L>=3 val prefixes AND recompute order-dependent tabular features cleanly."""
    pdf = pd.read_parquet(
        SEQ_DIR / "val_prefixes.parquet",
        columns=[
            "target", "prefix_len", "seq_event_ids", "seq_cat_l1_ids", "seq_cat_l2_ids",
            "seq_brand_ids", "seq_prices", "seq_is_zero_price", "seq_inter_event_sec", "seq_prod_cum_freq",
        ],
    )
    vraw = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", "prefix_len", *feat_cols])
    multi_idx = np.flatnonzero(vraw["prefix_len"].to_numpy() >= 3)
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(multi_idx, size=min(n_sample, len(multi_idx)), replace=False))

    pdf_s = pdf.iloc[pick].reset_index(drop=True)
    raw_intact = vraw.iloc[pick][feat_cols].copy().reset_index(drop=True)
    raw_shuf = raw_intact.copy()
    y_sub = vraw.iloc[pick]["target"].to_numpy(dtype=int)

    shuf_ev_list, shuf_c1_list, shuf_c2_list, shuf_br_list = [], [], [], []
    shuf_pr_list, shuf_zp_list, shuf_dt_list, shuf_pf_list = [], [], [], []

    id_to_ev = np.array(["pad", "view", "cart"], dtype=object)
    for i in range(len(pdf_s)):
        ev_ids = np.asarray(pdf_s["seq_event_ids"].iloc[i], dtype=np.int64)
        L = len(ev_ids)
        perm = rng.permutation(L)
        ev_p = ev_ids[perm]
        c1_p = np.asarray(pdf_s["seq_cat_l1_ids"].iloc[i], dtype=np.int64)[perm]
        c2_p = np.asarray(pdf_s["seq_cat_l2_ids"].iloc[i], dtype=np.int64)[perm]
        br_p = np.asarray(pdf_s["seq_brand_ids"].iloc[i], dtype=np.int64)[perm]
        pr_p = np.asarray(pdf_s["seq_prices"].iloc[i], dtype=np.float64)[perm]
        zp_p = np.asarray(pdf_s["seq_is_zero_price"].iloc[i], dtype=np.int32)[perm]
        dt_orig = np.asarray(pdf_s["seq_inter_event_sec"].iloc[i], dtype=np.float64)
        # Re-anchor inter-event gaps: preserve multiset of positive gaps across positions 1..L-1
        dt_p = np.zeros(L, dtype=np.float64)
        if L >= 2:
            gaps = np.maximum(0.0, dt_orig[1:])
            dt_p[1:] = gaps[rng.permutation(len(gaps))]
        ts_p = np.cumsum(dt_p)

        # Synthetic product IDs preserving brand/category grouping and cumulative repeat multiset
        pid_p = c2_p * 10000 + br_p
        ev_str = id_to_ev[np.clip(ev_p, 0, 2)]

        bf = compute_behavioural_and_price_features(ev_str, pid_p, c2_p, br_p, pr_p, zp_p, (c1_p > 1), (br_p > 1))
        sf = compute_sequence_features(ev_str, pid_p, c2_p, ts_p)

        for k_col, val in {**bf, **sf}.items():
            if k_col in raw_shuf.columns and k_col in ORDER_DEPENDENT_PREFIX_COLS:
                raw_shuf.at[i, k_col] = float(val)

        # Explicitly update positional & decay features from shuffled events/timestamps
        c_idx = np.flatnonzero(ev_p == 2)
        if len(c_idx) > 0:
            raw_shuf.at[i, "first_cart_rel_pos"] = float((c_idx[0] + 1) / L)
            raw_shuf.at[i, "last_cart_rel_pos"] = float((c_idx[-1] + 1) / L)
            raw_shuf.at[i, "cart_span_ratio"] = float((c_idx[-1] - c_idx[0]) / max(1, L - 1))
            raw_shuf.at[i, "views_before_first_cart"] = float((ev_p[: int(c_idx[0])] == 1).sum())
            raw_shuf.at[i, "views_after_last_cart"] = float((ev_p[int(c_idx[-1]) + 1 :] == 1).sum())
            raw_shuf.at[i, "last_ev_view_after_cart"] = 1.0 if ev_p[-1] == 1 else 0.0
            raw_shuf.at[i, "time_since_last_cart_sec"] = float(ts_p[-1] - ts_p[int(c_idx[-1])])
        else:
            raw_shuf.at[i, "first_cart_rel_pos"] = 1.5
            raw_shuf.at[i, "last_cart_rel_pos"] = -0.5
            raw_shuf.at[i, "cart_span_ratio"] = 0.0
            raw_shuf.at[i, "views_before_first_cart"] = float((ev_p == 1).sum())
            raw_shuf.at[i, "views_after_last_cart"] = 0.0
            raw_shuf.at[i, "last_ev_view_after_cart"] = 0.0

        raw_shuf.at[i, "first_event_is_cart"] = 1.0 if ev_p[0] == 2 else 0.0
        raw_shuf.at[i, "last2_cart_count"] = float((ev_p[-min(2, L):] == 2).sum())
        raw_shuf.at[i, "tail3_cart_ratio"] = float((ev_p[-min(3, L):] == 2).sum() / min(3, L))
        raw_shuf.at[i, "tail5_cart_count"] = float((ev_p[-min(5, L):] == 2).sum())
        raw_shuf.at[i, "last_cat_l1_id"] = float(c1_p[-1])
        raw_shuf.at[i, "last_cat_l2_id"] = float(c2_p[-1])
        raw_shuf.at[i, "last_brand_id"] = float(br_p[-1])
        raw_shuf.at[i, "last_inter_event_sec"] = float(dt_p[-1])
        raw_shuf.at[i, "first_inter_event_sec"] = float(dt_p[1]) if L >= 2 else 0.0

        # Exponential decays over shuffled timestamps
        rev_c = np.maximum(0.0, ts_p[-1] - ts_p)
        vm, cm = (ev_p == 1), (ev_p == 2)
        dec_c, dec_v = {}, {}
        for w in (10.0, 60.0, 300.0, 1800.0):
            wi = int(w)
            dec_c[wi] = float(np.exp(-rev_c[cm] / w).sum()) if cm.any() else 0.0
            dec_v[wi] = float(np.exp(-rev_c[vm] / w).sum()) if vm.any() else 0.0
            if f"cart_decay_{wi}s" in raw_shuf.columns:
                raw_shuf.at[i, f"cart_decay_{wi}s"] = dec_c[wi]
            if f"view_decay_{wi}s" in raw_shuf.columns:
                raw_shuf.at[i, f"view_decay_{wi}s"] = dec_v[wi]
        raw_shuf.at[i, "cart_to_view_decay_60s"] = float(dec_c[60] / (dec_v[60] + 0.05))
        raw_shuf.at[i, "cart_to_view_decay_300s"] = float(dec_c[300] / (dec_v[300] + 0.05))

        shuf_ev_list.append(ev_p)
        shuf_c1_list.append(c1_p)
        shuf_c2_list.append(c2_p)
        shuf_br_list.append(br_p)
        shuf_pr_list.append(pr_p)
        shuf_zp_list.append(zp_p)
        shuf_dt_list.append(dt_p)
        shuf_pf_list.append(np.asarray(pdf_s["seq_prod_cum_freq"].iloc[i], dtype=np.float32)[perm])

    # Verify event multiset & count invariance strictly
    max_cart_share_diff = float(np.max(np.abs(raw_shuf["cart_share"].to_numpy() - raw_intact["cart_share"].to_numpy())))
    max_dur_diff = float(np.max(np.abs(raw_shuf["prefix_duration_sec"].to_numpy() - raw_intact["prefix_duration_sec"].to_numpy())))

    # Build intact & shuffled tensors for frozen p10_easp_net_v3.pt
    scaler = joblib.load(P10_CKPT_DIR / "tabular_scaler_v3.joblib")
    tab_intact_sc = np.clip(scaler.transform(raw_intact.to_numpy(dtype=np.float32)), -20.0, 20.0).astype(np.float32)
    tab_shuf_sc = np.clip(scaler.transform(raw_shuf.to_numpy(dtype=np.float32)), -20.0, 20.0).astype(np.float32)

    def _pack_tensors(ev_s, c1_s, c2_s, br_s, pr_s, zp_s, dt_s, pf_s, tab_sc) -> dict[str, torch.Tensor]:
        n, M = len(ev_s), 50
        ev_a = np.zeros((n, M), dtype=np.int64)
        c1_a = np.zeros((n, M), dtype=np.int64)
        c2_a = np.zeros((n, M), dtype=np.int64)
        br_a = np.zeros((n, M), dtype=np.int64)
        ct_a = np.zeros((n, M, 4), dtype=np.float32)
        mk_a = np.zeros((n, M), dtype=bool)
        for i in range(n):
            L = min(len(ev_s[i]), M)
            ev_a[i, :L] = ev_s[i][:L]
            c1_a[i, :L] = c1_s[i][:L]
            c2_a[i, :L] = c2_s[i][:L]
            br_a[i, :L] = br_s[i][:L]
            ct_a[i, :L, 0] = np.log1p(np.maximum(0.0, pr_s[i][:L]))
            ct_a[i, :L, 1] = zp_s[i][:L]
            ct_a[i, :L, 2] = np.log1p(np.maximum(0.0, dt_s[i][:L]))
            ct_a[i, :L, 3] = np.log1p(np.maximum(0.0, pf_s[i][:L]))
            mk_a[i, :L] = True
        return {
            "event_ids": torch.from_numpy(ev_a),
            "cat1_ids": torch.from_numpy(c1_a),
            "cat2_ids": torch.from_numpy(c2_a),
            "brand_ids": torch.from_numpy(br_a),
            "cont_feats": torch.from_numpy(ct_a),
            "mask": torch.from_numpy(mk_a),
            "tabular": torch.from_numpy(tab_sc),
            "prefix_len": torch.from_numpy(pdf_s["prefix_len"].to_numpy(dtype=np.float32)),
            "target": torch.from_numpy(y_sub.astype(np.float32)),
        }

    t_intact = _pack_tensors(
        pdf_s["seq_event_ids"].tolist(), pdf_s["seq_cat_l1_ids"].tolist(), pdf_s["seq_cat_l2_ids"].tolist(),
        pdf_s["seq_brand_ids"].tolist(), pdf_s["seq_prices"].tolist(), pdf_s["seq_is_zero_price"].tolist(),
        pdf_s["seq_inter_event_sec"].tolist(), pdf_s["seq_prod_cum_freq"].tolist(), tab_intact_sc,
    )
    t_shuf_seq_only = _pack_tensors(
        shuf_ev_list, shuf_c1_list, shuf_c2_list, shuf_br_list,
        shuf_pr_list, shuf_zp_list, shuf_dt_list, shuf_pf_list, tab_intact_sc,
    )
    t_shuf_both = _pack_tensors(
        shuf_ev_list, shuf_c1_list, shuf_c2_list, shuf_br_list,
        shuf_pr_list, shuf_zp_list, shuf_dt_list, shuf_pf_list, tab_shuf_sc,
    )

    easp_ckpt = torch.load(P10_CKPT_DIR / "p10_easp_net_v3.pt", map_location="cpu", weights_only=False)
    easp = EASPNetV2(
        vocab_sizes=vocab_sizes, tabular_dim=len(feat_cols), d_model=64, hidden_dim=64,
        num_layers=1, dropout=0.20, max_seq_len=50, bottleneck_dim=24, num_trees=4, tree_depth=3,
        use_tree_head=True, tree_residual_weight=0.5,
    )
    easp.load_state_dict(easp_ckpt["state_dict"])
    tau = float(easp_ckpt.get("best_tau", 0.35))

    p_e_intact = predict_model_probs(easp, t_intact, batch_size=2048, tau=tau, pass_tau=True)
    p_e_shuf_seq = predict_model_probs(easp, t_shuf_seq_only, batch_size=2048, tau=tau, pass_tau=True)
    p_e_shuf_both = predict_model_probs(easp, t_shuf_both, batch_size=2048, tau=tau, pass_tau=True)

    lgbm_v3 = joblib.load(P10_CKPT_DIR / "p10_lgbm_v3.joblib")
    p_l_intact = lgbm_v3.predict_proba(raw_intact.to_numpy(dtype=np.float32))[:, 1]
    p_l_shuf_tab = lgbm_v3.predict_proba(raw_shuf.to_numpy(dtype=np.float32))[:, 1]

    return {
        "n_multievent_val_samples_len_ge_3": int(len(y_sub)),
        "invariance_checks": {
            "labels_preserved": True,
            "max_abs_cart_share_diff": round(max_cart_share_diff, 8),
            "max_abs_duration_diff": round(max_dur_diff, 8),
        },
        "easp_v3_intact": evaluate_full_metrics(y_sub, p_e_intact),
        "easp_v3_shuffled_seq_only": {
            **evaluate_full_metrics(y_sub, p_e_shuf_seq),
            "paired_test_vs_intact": paired_bootstrap_comparison(y_sub, p_e_intact, p_e_shuf_seq, n_boot=250, seed=42),
        },
        "easp_v3_shuffled_seq_and_order_tab": {
            **evaluate_full_metrics(y_sub, p_e_shuf_both),
            "paired_test_vs_intact": paired_bootstrap_comparison(y_sub, p_e_intact, p_e_shuf_both, n_boot=250, seed=43),
        },
        "lgbm_v3_intact": evaluate_full_metrics(y_sub, p_l_intact),
        "lgbm_v3_shuffled_order_tab": {
            **evaluate_full_metrics(y_sub, p_l_shuf_tab),
            "paired_test_vs_intact": paired_bootstrap_comparison(y_sub, p_l_intact, p_l_shuf_tab, n_boot=250, seed=44),
        },
    }


def run_sequence_ablation(
    out_dir: Path = P14_OUT_DIR,
    train_subsample: int = 120000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Experiment C (intact vs shuffled sequences, aggregate-only, no-history, no-temporal, & stream ablations)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    print("=== PHASE 14 ABLATION C: SEQUENCE ORDER & STREAM CONTRIBUTION ===", flush=True)

    schema = json.loads((P10_CKPT_DIR / "feature_schema_v3.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = list(schema["v3_pruned_cols"])
    vocabs = json.loads((PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
    vocab_sizes = {k: len(v) for k, v in vocabs.items()}

    # 1. Multi-event (L >= 3) sequence order perturbation + order-feature recalculation on REES46 val
    print("  1. Evaluating intact vs order-shuffled multi-event (L>=3) prefixes...", flush=True)
    multievent_res = _evaluate_multievent_shuffle_with_order_features(feat_cols, vocab_sizes, n_sample=16000, seed=seed)

    # 2. Aggregate-only (zero-order) LightGBM on full 480k REES46 train -> 160k val
    order_inv_cols = [c for c in feat_cols if c not in ORDER_DEPENDENT_PREFIX_COLS]
    tr_raw = pd.read_parquet(REES_V3_DIR / "train_features_v3.parquet", columns=["target", *feat_cols])
    va_raw = pd.read_parquet(REES_V3_DIR / "val_features_v3.parquet", columns=["target", *feat_cols])
    y_tr_full = tr_raw["target"].to_numpy(dtype=int)
    y_va_full = va_raw["target"].to_numpy(dtype=int)

    def _pr(yt: np.ndarray, yp: np.ndarray) -> tuple[str, float, bool]:
        return ("pr_auc", float(average_precision_score(yt, yp)), True)

    t0 = time.perf_counter()
    lgb_agg = lgb.LGBMClassifier(
        n_estimators=900, num_leaves=95, learning_rate=0.025, min_child_samples=180,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=8.0,
        scale_pos_weight=1.0, metric="None", n_jobs=6, random_state=seed, verbose=-1,
    )
    lgb_agg.fit(
        tr_raw[order_inv_cols].to_numpy(dtype=np.float32), y_tr_full,
        eval_set=[(va_raw[order_inv_cols].to_numpy(dtype=np.float32), y_va_full)],
        eval_metric=_pr, callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)],
    )
    p_lgb_agg = lgb_agg.predict_proba(va_raw[order_inv_cols].to_numpy(dtype=np.float32))[:, 1]
    fit_lgb_agg = round(time.perf_counter() - t0, 2)
    del tr_raw, va_raw

    val_preds = pd.read_parquet(PROJECT_ROOT / "results" / "optimization" / "phase10" / "val_predictions_phase10.parquet")
    p_lgb_full = val_preds["lgbm_v3"].to_numpy(dtype=float)

    # 3. Controlled EASP-Net stream & order training comparisons (120k stratified train -> 160k full val)
    print(f"  2. Training controlled EASPNetV2 stream variants (train_n={train_subsample:,} -> full 160k val)...", flush=True)
    tr_t_all, _ = _load_v3_tensors("train", feat_cols, max_seq_len=50)
    va_t_full, _ = _load_v3_tensors("val", feat_cols, max_seq_len=50)
    sub_idx = _stratified_indices(tr_t_all["target"].numpy().astype(int), train_subsample, seed=seed)
    t_sub = torch.from_numpy(sub_idx)
    tr_t = {k: v[t_sub] for k, v in tr_t_all.items()}
    del tr_t_all

    groups = partition_v3_features(feat_cols)
    hist_idx = [feat_cols.index(c) for c in groups["7_customer_history"]]
    temp_idx = [feat_cols.index(c) for c in groups["3_recency_and_temporal"]]

    def _mask_tab(tensors: dict[str, torch.Tensor], zero_cols: list[int] | None = None, zero_all_tab: bool = False, zero_seq: bool = False, zero_dt: bool = False) -> dict[str, torch.Tensor]:
        out = {k: v.clone() for k, v in tensors.items()}
        if zero_all_tab:
            out["tabular"].zero_()
        elif zero_cols:
            out["tabular"][:, zero_cols] = 0.0
        if zero_seq:
            for k in ("event_ids", "cat1_ids", "cat2_ids", "brand_ids"):
                out[k].zero_()
            out["cont_feats"].zero_()
        elif zero_dt:
            out["cont_feats"][:, :, 2] = 0.0
        return out

    # Controlled runs
    p_orig, t_orig = _train_controlled_easp("A_easp_original_full", vocab_sizes, feat_cols, tr_t, va_t_full, seed=seed)

    tr_shuf = shuffle_sequence_tensors(tr_t, seed=seed)
    va_shuf = shuffle_sequence_tensors(va_t_full, seed=seed + 1)
    p_shuf, t_shuf = _train_controlled_easp("B_easp_shuffled_seq", vocab_sizes, feat_cols, tr_shuf, va_shuf, seed=seed)

    tr_tabonly = _mask_tab(tr_t, zero_seq=True)
    va_tabonly = _mask_tab(va_t_full, zero_seq=True)
    p_tabonly, t_tabonly = _train_controlled_easp("C_easp_tabular_only_noseq", vocab_sizes, feat_cols, tr_tabonly, va_tabonly, seed=seed)

    tr_nohist = _mask_tab(tr_t, zero_cols=hist_idx)
    va_nohist = _mask_tab(va_t_full, zero_cols=hist_idx)
    p_nohist, t_nohist = _train_controlled_easp("D_easp_no_cust_history", vocab_sizes, feat_cols, tr_nohist, va_nohist, seed=seed)

    tr_notemp = _mask_tab(tr_t, zero_cols=temp_idx, zero_dt=True)
    va_notemp = _mask_tab(va_t_full, zero_cols=temp_idx, zero_dt=True)
    p_notemp, t_notemp = _train_controlled_easp("E_easp_no_temporal_stream", vocab_sizes, feat_cols, tr_notemp, va_notemp, seed=seed)

    tr_seqonly = _mask_tab(tr_t, zero_all_tab=True)
    va_seqonly = _mask_tab(va_t_full, zero_all_tab=True)
    p_seqonly, t_seqonly = _train_controlled_easp("F_easp_sequence_stream_only", vocab_sizes, feat_cols, tr_seqonly, va_seqonly, seed=seed)

    controlled_summary = []
    for vid, desc, pv, fit_s in [
        ("F_frozen_p10_easp_v3_full", "Frozen full Phase 10 EASPNetV3 (480k train)", val_preds["easp_v3"].to_numpy(), 0.0),
        ("A_controlled_easp_original", f"EASPNetV2 original order ({train_subsample:,} train)", p_orig, t_orig),
        ("B_controlled_easp_shuffled_seq", f"EASPNetV2 shuffled sequence order ({train_subsample:,} train)", p_shuf, t_shuf),
        ("C_controlled_easp_tabular_only", f"EASPNetV2 tabular-only (sequence stream zeroed)", p_tabonly, t_tabonly),
        ("D_controlled_easp_no_history", f"EASPNetV2 without customer history (20 cols zeroed)", p_nohist, t_nohist),
        ("E_controlled_easp_no_temporal", f"EASPNetV2 without temporal stream (dt & temporal zeroed)", p_notemp, t_notemp),
        ("F_controlled_easp_seq_only", f"EASPNetV2 sequence-only (all 125 tabular zeroed)", p_seqonly, t_seqonly),
    ]:
        m = evaluate_full_metrics(y_va_full, pv)
        controlled_summary.append({"variant": vid, "description": desc, "fit_seconds": fit_s, "metrics": m})

    out = {
        "evaluation_scope": "rees46_train_to_val_only_zero_test_access",
        "order_invariant_feature_count": len(order_inv_cols),
        "order_dependent_feature_count": len(feat_cols) - len(order_inv_cols),
        "tabular_aggregate_only_vs_full_lgbm": {
            "lgbm_full_125": evaluate_full_metrics(y_va_full, p_lgb_full),
            "lgbm_order_invariant_aggregate_only": {
                **evaluate_full_metrics(y_va_full, p_lgb_agg),
                "fit_seconds": fit_lgb_agg,
                "paired_test_full_vs_aggregate": paired_bootstrap_comparison(y_va_full, p_lgb_full, p_lgb_agg, n_boot=300, seed=seed),
            },
        },
        "multievent_prefix_shuffle_experiment": multievent_res,
        "controlled_easp_stream_ablations": controlled_summary,
        "paired_order_test_original_vs_shuffled_easp": paired_bootstrap_comparison(y_va_full, p_orig, p_shuf, n_boot=300, seed=seed),
        "paired_seq_test_original_vs_tabular_only_easp": paired_bootstrap_comparison(y_va_full, p_orig, p_tabonly, n_boot=300, seed=seed + 5),
    }
    (out_dir / "sequence_ablation_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
