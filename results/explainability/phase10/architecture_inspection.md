# Phase 12 Steps 2 & 3: Architecture & Schema Inspection Report

## 1. Schema V3 & Preprocessing Verification (`feature_schema_v3.json`)
- **Exact Feature Count:** `125` causal features (`v3_pruned_cols`, extending 89 `v2` features with prior user history + prefix transitions; dropped collinear: `['dt_p25', 'dt_p75', 'same_brand_v_to_c']`; `completion_ratio` strictly excluded from model inputs).
- **EASP-Net vs Tree Preprocessing Split:** GBDTs (`lgbm_v3`, `xgb_v3`, `prefix_lgb_v3`) consume **unscaled `float32[125]`**, whereas `easp_v3` consumes `tabular_scaler_v3.joblib` (`RobustScaler` trained on `train`) clipped to `[-20.0, 20.0]` alongside 5-stream observed sequence tensors (`0 <= t < prefix_len`).
- **Checkpoint Integrity Verified:** `p10_easp_net_v3.pt` `feat_cols` matches `feature_schema_v3.json` order 100%, `lgbm_v3.n_features_in_ == 125`, `xgb_v3.n_features_in_ == 125`, and `scaler_v3.n_features_in_ == 125`.

## 2. Primary Stacking Champion — `stack_oof_lr`
- **Architecture:** 2-level 5-fold user-disjoint Out-Of-Fold (`OOF`) Logistic Regression meta-stacker over 4 base learners + sequence length context.
- **Exact Meta Inputs (`[z_0, z_1, z_2, z_3, z_4]`):**
  1. `logit(clip(p_lgbm_v3))` — meta weight `beta_0 = +0.102042`
  2. `logit(clip(p_xgb_v3))` — meta weight `beta_1 = +0.203643`
  3. `logit(clip(p_prefix_lgb_v3))` (stage-routed `20%/40%/60%/80%`) — meta weight `beta_2 = +0.425136`
  4. `logit(clip(p_easp_v3))` (`EASPNetV2`, `best_tau=0.6750`) — meta weight `beta_3 = +0.279302`
  5. `log1p(n_events_prefix)` — meta weight `beta_4 = +0.015947`
- **Intercept:** `beta_0_intercept = +0.021361`; **Output:** `p_stack_lr = sigmoid(intercept + sum(beta_r * z_r))`.
- **Exact Explainability Consequence:** Because the meta-learner is linear in base-model logits, unrolling exact TreeSHAP margins + EASP-Net logit IG through `beta_0..beta_3` yields a **single exact additive attribution equation in final stacker logit space** with zero double-counting!

## 3. Co-Champion Ensemble — `ens_easp_lgb_xgb` (`best_val_model`)
- **Architecture:** Fixed probability-space convex weighted ensemble (`0.20 * p_easp_v3 + 0.40 * p_lgbm_v3 + 0.40 * p_xgb_v3`).
- **Crucial Contrast vs Phase 8 Hybrid:** Phase 8 `hybrid_easp_lgbm` fused in **logit space**; Phase 10 `ens_easp_lgb_xgb` fuses directly in **probability space**.
- **Exact Explainability Consequence:** Explaining `ens_easp_lgb_xgb` cleanly without ad-hoc rescaling requires operating natively in **probability space** for all three learners (`interventional` probability TreeSHAP for `lgbm_v3` & `xgb_v3`, paired with probability-space Integrated Gradients `target_space='probability'` for `easp_v3`) weighted by `(0.20, 0.40, 0.40)`.