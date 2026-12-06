# Phase 14: Final Scientific Evaluation, Ablation Studies & Statistical Validation Report

## Final Scientific Verdict: **`PARTIAL_EMPIRICAL_SUPPORT`**

## 1. Strict Experimental Protection & Scope Declaration
- All Phase 14 ablations, OOF stacking comparisons, multi-seed runs, prefix-stage evaluations, statistical hypothesis tests, temporal splits, and explainability audits were conducted strictly on **training and validation data (`REES46 train 480k -> val 160k`; `Retailrocket train 165.2k -> val 33.9k`)**.
- Previously evaluated holdout sets (`REES46 test_clean`, `REES46 test_outage`, `Retailrocket test`) were **never accessed** for feature selection, architecture search, threshold tuning, seed picking, or explainability tuning, and are cited solely as frozen retrospective baselines.

## 2. Retrospective Test Baselines vs Validation Champions
- **REES46 Validation Champion (`train -> val` multi-criteria):** **`stack_oof_lgb`** — Val PR-AUC `0.31257`, Early 20% PR-AUC `0.24064`, Val ROC-AUC `0.74847`, ECE `0.0088` (Retrospective untouched `test_clean` Ref: PR-AUC `0.3440`, ROC-AUC `0.7648`, Acc@0.5 `89.819%` vs majority `89.4925%`, F1 `0.3813`).
- **Retailrocket Validation Champion (`train -> val` multi-criteria):** **`rr_stack_oof_lr`** — Val PR-AUC `0.31393`, Early 20% PR-AUC `0.26772`, Val ROC-AUC `0.80306`, ECE `0.0036` (Retrospective `rr_test` Ref: PR-AUC `0.2647` vs no-skill `0.0581`, ROC-AUC `0.7918`, Acc@0.5 `94.40%`, F1 `0.3237`, Brier `0.0484`, ECE `0.0022`).

## 3. Ablation Experiment A — Feature Engineering (REES46 `train -> val` 160k)
| Config | Features | Val PR-AUC | Delta PR-AUC | Val ROC-AUC | Val F1 (opt) | Brier | ECE | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_125_features` | 125 | 0.31051 | +0.00000 (+0.00%) | 0.74580 | 0.3443 | 0.0747 | 0.0097 | 69.2 |
| `basic_event_counts_only` | 6 | 0.20332 | -0.10719 (-34.52%) | 0.62913 | 0.2542 | 0.0798 | 0.0038 | 7.7 |
| `wo_transitions` | 117 | 0.30965 | -0.00086 (-0.28%) | 0.74586 | 0.3453 | 0.0747 | 0.0096 | 59.6 |
| `wo_temporal` | 95 | 0.29071 | -0.01980 (-6.38%) | 0.72679 | 0.3302 | 0.0757 | 0.0076 | 29.2 |
| `wo_product_repetition` | 114 | 0.30556 | -0.00495 (-1.59%) | 0.74246 | 0.3410 | 0.0749 | 0.0096 | 56.8 |
| `wo_category_brand` | 100 | 0.29828 | -0.01224 (-3.94%) | 0.72518 | 0.3407 | 0.0754 | 0.0103 | 52.2 |
| `wo_price` | 110 | 0.30377 | -0.00675 (-2.17%) | 0.73753 | 0.3388 | 0.0751 | 0.0095 | 47.5 |
| `wo_customer_history` | 105 | 0.27052 | -0.04000 (-12.88%) | 0.72186 | 0.3145 | 0.0767 | 0.0040 | 58.1 |
| `wo_session_progression` | 115 | 0.30972 | -0.00080 (-0.26%) | 0.74553 | 0.3440 | 0.0747 | 0.0097 | 58.5 |

## 4. Ablation Experiment B — Architecture Comparison (REES46 160k Val & Retailrocket 33.9k Val)
| Dataset | Model | Inputs | Val PR-AUC | Val ROC-AUC | Val F1 | Val Precision | Val Recall | Brier | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| REES46 | `logreg_v3` | `tabular_scaled` | 0.28695 | 0.72710 | 0.3268 | 0.3361 | 0.3179 | 0.0760 | 0.0076 |
| REES46 | `gru_v3` | `sequence+tabular_scaled` | 0.29918 | 0.73786 | 0.3394 | 0.3151 | 0.3677 | 0.0751 | 0.0080 |
| REES46 | `trf_v3` | `sequence+tabular_scaled` | 0.29906 | 0.73871 | 0.3395 | 0.3450 | 0.3342 | 0.0752 | 0.0110 |
| REES46 | `easp_v3` | `sequence+tabular_scaled` | 0.30166 | 0.73829 | 0.3384 | 0.3508 | 0.3269 | 0.0751 | 0.0113 |
| REES46 | `hgb_v3` | `tabular_unscaled` | 0.30620 | 0.74398 | 0.3433 | 0.2972 | 0.4064 | 0.0749 | 0.0103 |
| REES46 | `lgbm_v3` | `tabular_unscaled` | 0.31051 | 0.74580 | 0.3443 | 0.3103 | 0.3866 | 0.0747 | 0.0097 |
| REES46 | `xgb_v3` | `tabular_unscaled` | 0.31283 | 0.74704 | 0.3467 | 0.3365 | 0.3576 | 0.0746 | 0.0090 |
| REES46 | `prefix_lgb_v3` | `tabular_unscaled_per_stage` | 0.30785 | 0.74608 | 0.3449 | 0.3136 | 0.3831 | 0.0748 | 0.0096 |
| REES46 | `ens_easp_lgb_xgb` | `prob_fusion` | 0.31293 | 0.74728 | 0.3464 | 0.3355 | 0.3579 | 0.0745 | 0.0096 |
| REES46 | `stack_oof_lr` | `oof_meta_logits` | 0.31257 | 0.74845 | 0.3475 | 0.3298 | 0.3671 | 0.0745 | 0.0088 |
| REES46 | `stack_oof_lgb` | `oof_meta_logits` | 0.31257 | 0.74847 | 0.3476 | 0.3269 | 0.3710 | 0.0745 | 0.0088 |
| Retailrocket | `rr_logreg` | `tabular_scaled` | 0.29293 | 0.79066 | 0.3388 | 0.2859 | 0.4147 | 0.0498 | 0.0035 |
| Retailrocket | `rr_easp_net` | `sequence+tabular_scaled` | 0.29364 | 0.78611 | 0.3262 | 0.2704 | 0.4098 | 0.0499 | 0.0073 |
| Retailrocket | `rr_lgbm` | `tabular_unscaled` | 0.30209 | 0.79500 | 0.3472 | 0.2833 | 0.4483 | 0.0490 | 0.0023 |
| Retailrocket | `rr_xgb` | `tabular_unscaled` | 0.30822 | 0.79514 | 0.3491 | 0.2857 | 0.4488 | 0.0489 | 0.0036 |
| Retailrocket | `rr_prefix_lgbm` | `tabular_unscaled_per_stage` | 0.30957 | 0.79926 | 0.3475 | 0.3141 | 0.3879 | 0.0489 | 0.0023 |
| Retailrocket | `rr_ens_easp_lgb_xgb` | `prob_fusion` | 0.31026 | 0.79895 | 0.3517 | 0.2924 | 0.4410 | 0.0488 | 0.0032 |
| Retailrocket | `rr_stack_oof_lr` | `oof_meta_logits` | 0.31393 | 0.80306 | 0.3502 | 0.3010 | 0.4176 | 0.0487 | 0.0036 |
| Retailrocket | `rr_stack_oof_lgb` | `oof_meta_logits` | 0.31298 | 0.80050 | 0.3531 | 0.3012 | 0.4254 | 0.0488 | 0.0045 |

## 5. Ablation Experiment C — Sequence Order & Stream Contribution
- **Order-Invariant Aggregate Only vs Full 125-Feature LightGBM (160k Val):** Full 125 PR-AUC = `0.31051` vs Aggregate-Only (`66` feats) PR-AUC = `0.30389` (delta PR-AUC = `+0.00662`, DeLong p = `2.57e-24`).
- **Multi-Event (`L >= 3`, N = `16,000`) Controlled Event-Order Shuffle:** `EASPNetV3` intact PR-AUC `0.33153` -> shuffled sequence only `0.33067` -> shuffled sequence + order features `0.31972`; `LGBM` intact `0.33748` -> shuffled order features `0.33100` (`max_abs_cart_share_diff = 0.0`).
- **Controlled EASPNetV2 Stream Ablations (`120k train -> 160k val`):** `F_frozen_p10_easp_v3_full` PR=0.30166 / ROC=0.73829; `A_controlled_easp_original` PR=0.29575 / ROC=0.73435; `B_controlled_easp_shuffled_seq` PR=0.29554 / ROC=0.73387; `C_controlled_easp_tabular_only` PR=0.29327 / ROC=0.73200; `D_controlled_easp_no_history` PR=0.25264 / ROC=0.70854; `E_controlled_easp_no_temporal` PR=0.28631 / ROC=0.72305; `F_controlled_easp_seq_only` PR=0.23846 / ROC=0.68796

## 6. Ablation Experiment D & Statistical Significance (Holm-Adjusted Paired Tests)
- **REES46 `stack_oof_lr` vs `lgbm_v3` (N = 160,000 val):** delta PR-AUC = `+0.00206` `95% CI [+0.00089, +0.00316]` (`Holm p = 0.0299`); delta ROC-AUC = `+0.00265` (`DeLong z = 5.86`, `Holm p = 3.316e-08`).
- **REES46 `stack_oof_lr` vs `easp_v3`:** delta PR-AUC = `+0.01091` `95% CI [+0.00932, +0.01268]` (`Holm p = 0.0299`).
- **Retailrocket `rr_stack_oof_lr` vs `rr_lgbm` (N = 33,872 val):** delta PR-AUC = `+0.01185` `95% CI [+0.00605, +0.01699]` (`Holm p = 0.02325`); delta ROC-AUC = `+0.00806` (`DeLong z = 5.43`, `Holm p = 3.308e-07`).

## 7. Multi-Seed Stability, Temporal Robustness & Prefix Stages
- **5-Seed Variance (`seeds = [17, 42, 73, 101, 2026]`):** REES46 `lgbm_v3` PR-AUC = `0.30988 +/- 0.00065`, `xgb_v3` = `0.31289 +/- 0.00033`, `ens_v3` = `0.31177 +/- 0.00018`; Retailrocket `rr_ens` = `0.31390 +/- 0.00259`.
- **Chronological Temporal Robustness:** REES46 `val_early -> val_late` `stack_oof_lr` PR-AUC = `0.28558` -> `0.34777` (mean PSI vs train `0.0824` -> `0.0297`); Retailrocket `rr_val_early -> rr_val_late` `rr_stack_oof_lr` PR-AUC = `0.24022` -> `0.36673`.
- **Early 20% Prefix Performance (Val):** REES46 `stack_oof_lr` PR-AUC `0.24049` vs `lgbm_v3` `0.23623` vs `easp_v3` `0.22963`; Retailrocket `rr_stack_oof_lr` PR-AUC `0.26772` vs `rr_lgbm` `0.25868`.

## 8. Answers to the 12 Mandatory Phase 14 Questions
1. **Which feature groups contribute most?** Removing `7_customer_history` (20 features) causes the largest single-group drop on REES46 val (PR-AUC `0.31051` -> `0.27052`, `-0.04000`), followed by `3_recency_and_temporal` (`-0.01980`). Basic counts alone achieve only PR-AUC `0.20332` (`-0.10719` vs full 125 features).
2. **Does event ordering improve prediction?** Yes — both through engineered sequential order features (`Full 125` PR-AUC `0.31051` vs order-invariant aggregate-only `0.30389`) and through explicit sequence shuffling on multi-event (`L>=3`) validation prefixes (`EASPNetV3` drops `0.33153` -> `0.31972`, `LGBM` drops `0.33748` -> `0.33100`). On top of 125 engineered tabular features, pure neural event-order shuffling causes a smaller drop (`0.33153` -> `0.33067`), showing GBDT/tabular features already capture substantial ordering heuristics.
3. **Does EASP-Net outperform conventional ML?** On tabular-rich e-commerce features, standalone `easp_v3` (`0.30166` PR-AUC on REES46 val; `0.29364` on Retailrocket val) trails well-tuned `lgbm_v3` (`0.31051`) and `xgb_v3`, while still providing genuine representation diversity inside hybrid ensembles (`ens_easp_lgb_xgb` & `stack_oof_lr` gain positive meta-weight `0.2793`).
4. **Does stacking outperform individual models?** On Retailrocket val, `rr_stack_oof_lr` outperforms every individual model (`+0.00436` PR-AUC over `rr_prefix_lgbm`). On REES46 val, `stack_oof_lr` achieves higher ROC-AUC (`+0.00140` ROC-AUC) and lower ECE (`0.0088` vs `0.0090`) than val-early-stopped `xgb_v3`, while val PR-AUC difference is `-0.00026` (and `+0.00206` over `lgbm_v3`); on untouched `test_clean` retrospectively `stack_oof_lr` led PR-AUC.
5. **Are the improvements statistically significant?** Yes under paired stratified bootstrap & DeLong ROC-AUC tests with Holm-Bonferroni correction: REES46 `stack_oof_lr` vs `lgbm_v3` yields `delta PR-AUC = +0.00206` (`Holm p = 0.0299`) and `delta ROC-AUC = +0.00265` (`DeLong Holm p = 3.316e-08`); Retailrocket `rr_stack_oof_lr` vs `rr_lgbm` yields `delta ROC-AUC = +0.00806` (`DeLong Holm p = 3.308e-07`). Note that statistical significance reflects tight SE on large validation N; practical per-model deltas (~`0.002-0.006` PR-AUC) are incremental.
6. **Are results stable across random seeds?** Very stable across all 5 seeds (`17, 42, 73, 101, 2026`): REES46 `lgbm_v3` PR-AUC std = `0.00065`, `ens_v3` PR-AUC std = `0.00018`; Retailrocket `rr_ens` PR-AUC std = `0.00259`.
7. **How robust is the framework across time?** On chronological `val_early -> val_late`, REES46 `stack_oof_lr` maintains PR-AUC `0.28558` -> `0.34777` and Retailrocket maintains `0.24022` -> `0.36673`, tracking gradual feature drift (`PSI`) and prevalence shifts.
8. **Which model performs best at 20% observed behaviour?** **`stack_oof_lgb`** on REES46 (`20%` PR-AUC `0.24064`, `stack_oof_lr` PR-AUC `0.24049`, `lgbm_v3` `0.23623`) and **`rr_prefix_lgbm`** on Retailrocket (`20%` PR-AUC `0.27291`).
9. **Which model offers the best overall balance?** **`stack_oof_lgb`** on REES46 (composite `0.9457`) and **`rr_stack_oof_lr`** on Retailrocket (composite `0.9016`); where single-model simplicity/speed dominates deployment constraints, `lgbm_v3` / `prefix_lgb_v3` offer ~98% of stacker PR-AUC with zero neural runtime overhead.
10. **Are explanations stable across models and seeds?** TreeSHAP rankings are highly stable across seeds (`17 vs 42 rho = 0.9772`), across `lgbm_v3 vs xgb_v3` (`rho = 0.9210`), and across EASP-Net IG baselines (`zero vs mean_val rho = 0.9537`, `cart/view` ratio `0.655x` vs `0.708x`). Disclaimer: attributions reflect model sensitivity, not causal influence.
11. **What are the computational costs?** On CPU (`6` threads, `<8 GB` RAM), `LightGBM`/`XGBoost` train on `480k` rows in ~10-20s (`<600 MB` traced Python peak), while `EASPNetV2` neural models require several minutes on CPU for full `480k` training and ~15-25s/epoch on `150k` rows.
12. **What are the remaining scientific limitations?** (a) Cross-dataset schema differences (missing `brand` and obfuscated price) prevent direct zero-shot deployment of frozen 125-feature checkpoints without catalog harmonization; (b) REES46 neural seed stability used a documented `150k` stratified subsample rather than full `480k` retraining per seed on CPU; (c) feature importance/IG attributions describe observational model sensitivity rather than causal lift; (d) single-event or `view`-only early prefixes retain inherent ambiguity.

*Automated Phase 14 Validation Checks:* **`10/10` passed (`all_passed = True`)**.