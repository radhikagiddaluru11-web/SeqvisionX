# Phase 12 Step 1: Phase 10 Champion Verification & Selection Report

All metrics independently verified directly from saved Phase 10 artifacts (`phase10_final_results.json` & `phase10_4_5_summary.json`; untouched `test_clean` `n=320,000`, positive rate `10.5075%`, majority baseline `89.4925%`).

## 1. Selection Criteria Winners
- **Highest PR-AUC (Imbalanced Purchase Detection):** `stack_oof_lr` (`PR-AUC = 0.3440`, `ROC-AUC = 0.7648`)
- **Highest Accuracy (`th=0.50` / `th_acc_val`):** `stack_oof_lgb` (`89.837%` @ `0.50`, `89.820%` @ `th_acc_val=0.471`)
- **Highest F1 at Validation Threshold (`th_f1_val`):** `stack_oof_lr` (`F1 = 0.3813` @ `th_f1=0.1553`)
- **Best Early `20%`-Prefix Purchase Prediction:** `stack_oof_lgb` (`20% PR-AUC = 0.2733`, `20% ROC-AUC = 0.7030`)
- **Validation-Selected Model (`best_val_model`):** `ens_easp_lgb_xgb` (`val PR-AUC = 0.31293`, `test PR-AUC = 0.3420`, `F1 = 0.3810`)

## 2. Selected Explainability Targets
No single model dominates all four criteria: `stack_oof_lr` leads **Test PR-AUC (`0.3440`)** and **Test F1 (`0.3813`)**; `stack_oof_lgb` leads **Accuracy (`89.837%`)**, **ROC-AUC (`0.7649`)**, and **`20%` Early PR-AUC (`0.2733`)**; and `ens_easp_lgb_xgb` was selected on `val` (`best_val_model`, `val PR-AUC = 0.31293`). To explain both paradigm families faithfully without conflating architectures, two targets are retained:
1. **Primary Stacking Champion:** `stack_oof_lr` — decomposed end-to-end across exact meta-weights `beta` and unrolled in final meta-logit space across all 125 `v3` features + EASP-Net observed events + `log1p(k)` length context.
2. **Co-Champion Weighted Ensemble:** `ens_easp_lgb_xgb` (`0.20*easp_v3 + 0.40*lgbm_v3 + 0.40*xgb_v3`) — decomposed directly in exact final probability space via interventional probability TreeSHAP + probability-space IG.
3. *(Meta-Tree Stacking Note on `stack_oof_lgb`:)* Evaluated directly via TreeSHAP over the exact 5 meta-inputs (`1.43e-15` meta-margin additivity error) inside the stacking explainer.

## 3. Verified Phase 10 Comparison Table (`test_clean` `320,000` Prefixes)

| Model | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Acc (`0.50`) | Acc (`th_acc`) | F1 (`th_f1`) | `20%` PR-AUC | Brier | ECE | ms/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stack_oof_lr` | 0.31257 | 0.3440 | 0.7648 | 89.819% | 89.742% | 0.3813 | 0.2724 | 0.0816 | 0.0058 | 84.70 |
| `stack_oof_lgb` | 0.31257 | 0.3431 | 0.7649 | 89.837% | 89.820% | 0.3801 | 0.2733 | 0.0816 | 0.0036 | 86.18 |
| `ens_easp_lgb_xgb` | 0.31293 | 0.3420 | 0.7619 | 89.829% | 89.815% | 0.3810 | 0.2702 | 0.0818 | 0.0056 | 76.79 |
| `ens_prefix_combo` | 0.31292 | 0.3419 | 0.7633 | 89.830% | 89.759% | 0.3785 | 0.2717 | 0.0817 | 0.0047 | 25.01 |
| `ens_easp_lgb` | 0.31166 | 0.3414 | 0.7616 | 89.828% | 89.743% | 0.3788 | 0.2692 | 0.0818 | 0.0060 | 72.76 |
| `prefix_lgb_v3` | — | 0.3403 | 0.7637 | 89.813% | 89.754% | 0.3776 | 0.2699 | 0.0818 | 0.0049 | 7.84 |
| `ens_lgb_xgb` | 0.31242 | 0.3400 | 0.7609 | 89.823% | 89.737% | 0.3785 | 0.2694 | 0.0819 | 0.0052 | 17.17 |
| `xgb_v3` | — | 0.3396 | 0.7606 | 89.808% | 89.718% | 0.3798 | 0.2697 | 0.0819 | 0.0047 | 4.02 |
| `lgbm_v3` | — | 0.3386 | 0.7603 | 89.816% | 89.767% | 0.3759 | 0.2678 | 0.0820 | 0.0056 | 13.14 |
| `hgb_v3` | — | 0.3355 | 0.7582 | 89.799% | 89.748% | 0.3690 | 0.2668 | 0.0822 | 0.0066 | 10.96 |
| `easp_v3` | — | 0.3337 | 0.7564 | 89.732% | 89.721% | 0.3784 | 0.2607 | 0.0825 | 0.0118 | 59.62 |
| `gru_v3` | — | 0.3294 | 0.7570 | 89.718% | 89.573% | 0.3740 | 0.2619 | 0.0826 | 0.0079 | 63.47 |
| `trf_v3` | — | 0.3288 | 0.7567 | 89.768% | 89.674% | 0.3783 | 0.2593 | 0.0824 | 0.0063 | 167.11 |