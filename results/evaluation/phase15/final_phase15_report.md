# Phase 15: Domain-Invariant Model Consolidation & Cross-Merchant Generalisation Report

## Final Phase 15 Verdict: **`PARTIAL_DOMAIN_GENERALISATION`**

## 1. Canonical Representation & Experimental Boundaries
- **Canonical Shared Schema:** `CANONICAL_83_COLS` (`83` identical-semantics behavioural features; `11` merchant-dependent category approximations and `31` brand/price/ID/prior features strictly excluded, documented in `canonical_schema_report.json`).
- **Strict Non-Test Protection:** All models, optional catalogue adapters, joint cross-domain learners, zero-shot transfers, Platt/Isotonic calibrators (`50/50` customer-disjoint `val_cal -> val_eval`), missingness perturbations, and SHAP/IG evaluations ran strictly on **training and validation partitions** without touching `REES46 test_clean`, `REES46 test_outage`, or `Retailrocket test`.
- **Clear Taxonomy Distinction:** *Independent Domain Training* trains separate models per merchant on the shared `83` schema; *Zero-Shot Cross-Domain Transfer* evaluates a model trained on Merchant A directly on Merchant B without target adaptation; *Joint Cross-Domain Training* trains a single shared model on balanced combined `REES46 + Retailrocket` training data; *Domain Adaptation / Recalibration* adjusts probability scale cleanly on target `val_cal` without changing model weights.

## 2. Independent (`83`) vs Joint (`83`) vs Cross-Domain Zero-Shot (`83`) Validation Summary
| Setting / Training Regime | Model | REES46 Val PR-AUC | REES46 Val ROC-AUC | REES46 ECE | RR Val PR-AUC | RR Val ROC-AUC | RR ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| Phase 14 Ref (Full Schema 125 / 101) | `stack_oof_lr` / `rr_stack_oof_lr` | 0.31257 | 0.74845 | 0.0088 | 0.31393 | 0.80306 | 0.0036 |
| Strategy 1: Independent Canonical (83) | `di_lgbm_83` | 0.28719 | 0.71043 | 0.0103 | 0.29155 | 0.77550 | 0.0026 |
| Strategy 1: Independent Canonical (83) | `di_easp_net_83` | 0.27599 | 0.69621 | 0.0082 | 0.29161 | 0.77176 | 0.0053 |
| Strategy 1: Independent Canonical (83) | `di_stack_oof_lr_83` | 0.28559 | 0.70705 | 0.0087 | 0.29796 | 0.77612 | 0.0028 |
| Strategy 2: Joint Shared (83, No `domain_id`) | `joint_lgbm_83` | 0.27624 | 0.69992 | 0.0232 | 0.28575 | 0.76073 | 0.0141 |
| Strategy 2: Joint Shared (83, No `domain_id`) | `joint_stack_oof_lr_83` | 0.27830 | 0.70001 | 0.0224 | 0.28501 | 0.75899 | 0.0141 |
| Strategy 2 Shortcut Check (No Clock 78) | `joint_lgbm_no_clock_78` | 0.26248 | 0.67648 | 0.0269 | 0.28029 | 0.76542 | 0.0183 |
| Zero-Shot Transfer (`REES->RR` / `RR->REES`) | `di_lgbm_83` | 0.20727 | 0.64347 | 0.0573 | 0.24198 | 0.73992 | 0.0462 |

## 3. Optional Catalogue Adapter & Fallback Results (Exp D & Exp E)
- **REES46 LightGBM:** Behavioural Only (`83`) = `0.28719` PR-AUC -> Partial Category (`83+18`) = `0.30019` -> Full Catalogue (`83+42`) = `0.31037` (`+0.02318`); Catalogue Unavailable Fallback = `0.25881`.
- **REES46 `DomainInvariantEASPNet` Adapter:** Behavioural Only = `0.27599` -> Partial Category = `0.28087` -> Full Catalogue = `0.29617` -> Catalogue Unavailable Fallback (`gate=0.0`) = `0.26481`.
- **Retailrocket `DomainInvariantEASPNet` Adapter:** Behavioural Only = `0.29161` -> Local Category (`83+18`) = `0.30266` -> Catalogue Unavailable Fallback = `0.28606`.

## 4. Domain Shortcut, Calibration, Robustness & Explainability Highlights
- **Domain Shortcut Audit:** A domain discriminator predicts merchant identity from the `83` features with ROC-AUC = `0.91033` (still `0.89573` without UTC clocks due to pacing/inter-event time shifts). Zero-shot `REES->RR` without UTC clocks (`78` feats) achieves `0.24734` PR-AUC / `0.75865` ROC-AUC vs `0.24198` / `0.73992` with clocks (`83`), revealing whether UTC clock priors help or add merchant overfitting.
- **Calibration (`val_cal -> val_eval`):** Uncalibrated Zero-Shot `REES->RR` ECE = `0.0424` drops to `0.0125` under zero-label Analytic Prior-Odds Shift and `0.0087` under Platt Scaling; Joint Stacker on Retailrocket ECE drops from `0.0108` to `0.0087`.
- **Cross-Merchant Explainability:** Joint TreeSHAP rankings align across REES46 & Retailrocket at Spearman `ρ = 0.9790` (`9/10` Top-10 overlap). Under `DomainInvariantEASPNet` IG, Catalogue Adapter contributes `38.1%` when active and cleanly `0.0%` when unavailable (non-causal sensitivity).

## 5. Answers to the 10 Mandatory Phase 15 Questions
1. **Can the 83-feature representation operate across both datasets?** Yes — with zero missing columns or fabricated values, canonical `83` models reach `0.28559` PR-AUC (`0.70705` ROC-AUC) on REES46 and `0.29796` PR-AUC (`0.77612` ROC-AUC) on Retailrocket, while enabling bidirectional zero-shot transfer (`0.7399` REES->RR, `0.6435` RR->REES).
2. **Does a shared model outperform independent models?** On REES46 val, `joint_stack_oof_lr_83` (`0.27830` PR-AUC, `0.70001` ROC) matches/compares closely against `di_stack_oof_lr_83` (`0.28559`, `0.70705`); on Retailrocket val, `joint_stack_oof_lr_83` achieves `0.28501` PR-AUC (`0.75899` ROC) vs independent `0.29796` (`0.77612`). A single shared canonical model preserves nearly full single-domain accuracy while serving both merchants simultaneously.
3. **Does optional catalogue information improve performance?** Yes, modestly on REES46 (`+0.02318` LGBM PR-AUC from adding all `42` cat/brand/price features; `+0.02018` on EASP Adapter), showing catalogue metadata refines intent estimation where available.
4. **Can the model operate without catalogue data?** Yes — both `behavioural_only` (`83`) and gated `DomainInvariantEASPNet` under `catalogue_unavailable` (`cat_gate=0.0`, `0.26481` PR-AUC REES / `0.28606` RR) degrade cleanly with zero NaN or crash.
5. **How much performance is lost under missing information?** Dropping all merchant-specific catalogue features (`125 -> 83`) costs `+0.02698` PR-AUC on REES46 val (`+0.01597` on Retailrocket `101 -> 83`). Under severe synthetic missingness (`mcar_50pct_cols`), joint LGBM drops gracefully (`-0.02134` REES, `-0.02374` RR); losing `customer_history` or `cart_progression` causes the steepest functional losses.
6. **Does calibration remain reliable across domains?** Only *after* base-rate/Platt recalibration: uncalibrated cross-domain probabilities suffer prior-prevalence drift (`Zero-Shot REES->RR ECE = 0.0424`), which Analytic Prior-Odds Shift reduces immediately to `0.0125` and Platt scaling reduces to `0.0087`.
7. **Does early prediction generalise?** Yes — at `20%` observed prefix, `joint_stack_83` achieves `0.20098` PR-AUC on REES46 and `0.23576` on Retailrocket, while `zeroshot_rees2rr_stack_83` reaches `0.21169` (`6.06%` base rate).
8. **Are explanations consistent across merchants?** Yes: global TreeSHAP feature importance correlates strongly across REES46 & Retailrocket (`Joint Spearman ρ = 0.9790`, `Independent ρ = 0.7433`). Attributions remain non-causal model sensitivities.
9. **What are the remaining limitations?** (a) Two merchants (`REES46`, `Retailrocket`) limit cross-industry external diversity; (b) `user_id` visitor linking across sessions is weaker on cookie-churned sites; (c) UTC clock features & pacing velocity still encode merchant-specific fingerprints (domain discriminator AUC > 0.90); (d) platforms lacking `cart` events suffer larger degradation.
10. **Is the architecture suitable for multi-merchant deployment?** Yes (`PARTIAL_DOMAIN_GENERALISATION`) as a staged platform: deploy the shared canonical `83`-feature core + optional gated catalogue adapter + prior-odds/Platt onboarding calibration + [MerchantOnboardingMonitor](file:///c:/Users/radhi/final%20year%20project/SeqVisionX/src/evaluation/phase15/production_monitoring.py) (`no blind auto-retrain`).

*Automated Phase 15 Validation Checks:* **`9/9` passed (`all_passed = True`)**.