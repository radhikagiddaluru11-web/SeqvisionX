# Phase 1: Hybrid Architecture Inspection Report — `hybrid_easp_lgbm`

**Evaluated Champion:** `hybrid_easp_lgbm` (Phase 4–8 Optimization Champion)
**Saved Thresholds (`val`-selected in `results/optimization/final_optimization_results.json`):**
- `th_default_05 = 0.50` (`test_clean` accuracy: `89.558%`)
- `th_acc_val = 0.468` (`test_clean` accuracy: `89.538%`, PR-AUC: `0.2802`, ROC-AUC: `0.7224`, Brier: `0.0855`, ECE: `0.0037`)
- `th_f1_val = 0.151755` (`test_clean` F1: `0.3343`, accuracy: `82.94%`)

---

## 1. Component Inference Pipelines

### A. Neural Sequence Component — `opt_easp_net_v2` (`EASPNetV2`)
- **Checkpoint:** `checkpoints/optimization/opt_easp_net_v2.pt` (`best_tau = 0.7214285714285714`).
- **Inputs:**
  1. Sequence event streams (`max_seq_len=50`, strictly padded to `mask` for `0 <= t < k_eff`):
     - Discrete tokens (`int64`): `event_ids`, `cat1_ids`, `cat2_ids`, `brand_ids` (`padding_idx=0` in `SequenceEventEncoder`).
     - Continuous per-event kinematics (`float32[L, 4]`): `[log1p(price), is_zero_price, log1p(dt_sec), log1p(prod_cum_freq)]`.
  2. Tabular vector (`float32[89]`): `selected_feature_cols` from `checkpoints/optimization/feature_schema_v2.json`, normalized with `checkpoints/optimization/tabular_scaler_v2.joblib` (`RobustScaler` slice over `selected_feature_cols` indexed within `all_v2_cols` (`107` cols)) and clipped to `[-20.0, 20.0]`.
  3. Prefix length scalar `prefix_len` (`k_eff`), normalized via `log1p(k_eff) / log1p(50)` for the adaptive sequence-vs-tabular gate.
- **Computational Path (`src/optimization/optimized_models.py`):**
  - `SequenceEventEncoder` → packed single-layer `GRU(64, 64)` → `MaskedTemporalAttention` (`alpha`) + `last_valid_hidden` → `h_seq [B, 64]`.
  - Residual tabular block (`tab_skip + tab_mlp`) → `h_tab [B, 64]`.
  - Adaptive gate `g = sigmoid(Linear([h_seq, h_tab, norm_len]))`, fused latent `u = g * h_seq + (1 - g) * h_tab`.
  - Dual logit head: $\ell_{\text{easp}}(x) = \text{direct\_linear}([u, x_{\text{tab}}^{\text{scaled}}]) + 0.5 \cdot \text{DifferentiableTreeHead}(\text{bottleneck}(u), \tau)$, probability $p_{\text{easp}}(x) = \sigma(\ell_{\text{easp}}(x))$.

### B. Gradient Boosted Decision Tree Component — `opt_lightgbm_v2` (`LGBMClassifier`)
- **Checkpoint:** `checkpoints/optimization/opt_lightgbm_v2.joblib`.
- **Inputs:** **Unscaled** `float32[89]` matrix over the identical `89` ordered `selected_feature_cols` (`completion_ratio` excluded).
- **Outputs:** Raw log-odds margin $\ell_{\text{lgb}}(x)$ (`model.predict(X, raw_score=True)`) and calibrated probability $p_{\text{lgb}}(x) = \sigma(\ell_{\text{lgb}}(x))$ (`model.predict_proba(X)[:, 1]`).
- **Existing TreeSHAP Space (`src/explainability/shap_explainer.py`):** Exact additive log-odds margin decomposition:
  $$\ell_{\text{lgb}}(x) = \phi_0^{\text{lgb}} + \sum_{j=1}^{89} \phi_j^{\text{lgb}}(x)$$
  where $\phi_0^{\text{lgb}} = -2.533881$ (`base_probability = 7.35%`), achieving $\sim 10^{-15}$ margin additivity error.

---

## 2. Exact Hybrid Fusion Formula (`src/optimization/phase5_6_7_pipeline.py`)

Verified directly at lines `322–330` and `457–460` of `src/optimization/phase5_6_7_pipeline.py` (and `blend_weight_easp = 0.15` in `results/optimization/final_optimization_results.json`):

> **Fusion Space:** **Linear weighted averaging in log-odds (logit) space** (NOT probability averaging and NOT a learned second-stage meta-network).

$$\tilde{p}_{\text{easp}} = \text{clip}(p_{\text{easp}}, 10^{-6}, 1 - 10^{-6}), \qquad \tilde{p}_{\text{lgb}} = \text{clip}(p_{\text{lgb}}, 10^{-6}, 1 - 10^{-6})$$
$$\ell_{\text{easp}}^{\text{clip}} = \log\!\left(\frac{\tilde{p}_{\text{easp}}}{1 - \tilde{p}_{\text{easp}}}\right), \qquad \ell_{\text{lgb}}^{\text{clip}} = \log\!\left(\frac{\tilde{p}_{\text{lgb}}}{1 - \tilde{p}_{\text{lgb}}}\right)$$
$$\ell_{\text{hyb}}(x) = w_{\text{easp}}\,\ell_{\text{easp}}^{\text{clip}}(x) + w_{\text{lgbm}}\,\ell_{\text{lgb}}^{\text{clip}}(x), \qquad w_{\text{easp}} = 0.15,\quad w_{\text{lgbm}} = 0.85$$
$$p_{\text{hyb}}(x) = \sigma\!\left(\ell_{\text{hyb}}(x)\right)$$

*(Note: For any non-saturated sample where $p \in (10^{-6}, 1 - 10^{-6})$, $\ell^{\text{clip}} = \ell$ identically to float64 precision.)*

---

## 3. Mathematically Consistent Unified Hybrid Attribution Design (Phase 3 Foundation)

Because `hybrid_easp_lgbm` fuses components **linearly in logit space** with convex weights $w_{\text{easp}} + w_{\text{lgbm}} = 1.0$:
1. **Why naive raw summation fails:** Unweighted $\psi_j^{\text{easp}} + \phi_j^{\text{lgb}}$ would double the logit scale ($1 + 1 = 2 \neq 1$), violate completeness against $\ell_{\text{hyb}}$, and ignore the actual $0.15 : 0.85$ fusion weights.
2. **Exact Weighted Logit-Space Hybrid Decomposition:**
   - **Hybrid baseline logit:** $\ell_0^{\text{hyb}} = w_{\text{easp}}\,\ell_{\text{easp}}(b^{\text{easp}}) + w_{\text{lgbm}}\,\phi_0^{\text{lgb}}$, where $b^{\text{easp}}$ is EASP-Net's `train_reference` baseline (`p ≈ 4.89%`) and $\phi_0^{\text{lgb}}$ is LightGBM's empirical TreeSHAP expected margin (`-2.533881`, `p ≈ 7.35%`).
   - **Hybrid observed-event attributions** ($0 \le t < k_{\text{eff}}$):
     $$\Phi_t^{\text{ev}}(x) = w_{\text{easp}} \cdot \psi_t^{\text{ev}}(x)$$
   - **Hybrid feature attributions** ($1 \le j \le D$, $D=89$):
     $$\Phi_j^{\text{feat}}(x) = \underbrace{w_{\text{easp}} \cdot \psi_j^{\text{tab}}(x)}_{\text{EASP-Net weighted share}} + \underbrace{w_{\text{lgbm}} \cdot \phi_j^{\text{lgb}}(x)}_{\text{LightGBM weighted share}}$$
   - **Exact Completeness Identity:**
     $$\ell_0^{\text{hyb}} + \sum_{t=0}^{k_{\text{eff}}-1} \Phi_t^{\text{ev}}(x) + \sum_{j=1}^{D} \Phi_j^{\text{feat}}(x) = \ell_{\text{hyb}}(x) - \varepsilon_{\text{hyb}}(x)$$
     where $|\varepsilon_{\text{hyb}}(x)| = w_{\text{easp}}|\varepsilon_{\text{IG}}(x)| + w_{\text{lgbm}}|\varepsilon_{\text{SHAP}}(x)| + \varepsilon_{\text{clip}} \approx 0.15 \cdot \varepsilon_{\text{IG}}$ ($\sim 10^{-5}$ in logit space).
3. **Component-Level & Probability-Space Decomposition:**
   - **Component logit contributions** relative to baseline: $\Delta \ell_{\text{easp}}^{\text{hyb}} = w_{\text{easp}}(\ell_{\text{easp}}(x) - \ell_{\text{easp}}(b^{\text{easp}}))$ and $\Delta \ell_{\text{lgb}}^{\text{hyb}} = w_{\text{lgbm}}(\ell_{\text{lgb}}(x) - \phi_0^{\text{lgb}})$, summing exactly to $\Delta \ell_{\text{hyb}}$.
   - **Probability-space component split (2-player exact Shapley decomposition of $\sigma$):** Exact Shapley attribution of $p_{\text{hyb}}(x) - p_0^{\text{hyb}}$ between the EASP-Net channel and LightGBM channel using the 4 coalition evaluations $(\emptyset, \{\text{EASP}\}, \{\text{LGBM}\}, \{\text{EASP, LGBM}\})$, preserving additivity $\Delta p_{\text{easp}} + \Delta p_{\text{lgb}} = p_{\text{hyb}}(x) - p_0^{\text{hyb}}$ cleanly without double counting.
   - **Tabular representation distinction & limitation:** `opt_lightgbm_v2` consumes unscaled `float32` tabular values while `opt_easp_net_v2` consumes `RobustScaler`-normalized, `[-20, 20]`-clipped tabular values + sequential events; furthermore, EASP-Net's sequence stream and engineered tabular prefix summaries share overlapping historical events, so event vs. tabular attribution reflects sensitivity across input channels rather than independent causal mechanisms.
