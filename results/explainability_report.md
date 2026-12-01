# Phase 8: Explainable AI (XAI) Analysis Report

**Generated:** 2026-12-01 21:21:14  
**Runtime:** 33.73s | **Peak RSS:** 648.21 MB

## 1. Explanation Consistency & Faithfulness Metrics
- **Global TreeSHAP Spearman Rank Consistency (`LightGBM` vs `XGBoost`):** `0.9159`
- **Global TreeSHAP Spearman Rank Consistency (`LightGBM` vs `SeqDT`):** `0.7271`
- **Cross-Stage Consistency (`LightGBM` 20% vs 80% global |SHAP|):** `0.9462`
- **EASP-Net Attention vs. Leave-One-Event-Out Perturbation Faithfulness (Spearman ρ, n=120):** `0.282`

## 2. Top 12 Global Behavioural Drivers (LightGBM TreeSHAP & Permutation Importance)

| Rank | Feature (TreeSHAP) | Mean |SHAP| | Mean Signed SHAP | Top Permutation Feature | PR-AUC Drop |
|---:|---|---:|---:|---|---:|
| 1 | `hour_sin` | 0.18160 | +0.00034 | `hour_sin` | 0.01398 |
| 2 | `std_nonzero_price` | 0.16794 | +0.00427 | `missing_cat_ratio` | 0.00605 |
| 3 | `category_entropy` | 0.11003 | +0.00426 | `max_product_repeat_count` | 0.00569 |
| 4 | `missing_brand_ratio` | 0.07352 | +0.01048 | `std_nonzero_price` | 0.00494 |
| 5 | `last_prod_repeat_count` | 0.06743 | +0.01055 | `category_entropy` | 0.00386 |
| 6 | `hour_cos` | 0.05971 | +0.00690 | `first_inter_event_sec` | 0.00353 |
| 7 | `max_product_repeat_count` | 0.05432 | +0.00819 | `missing_brand_ratio` | 0.00321 |
| 8 | `last_price_vs_mean_ratio` | 0.05339 | -0.00020 | `hour_cos` | 0.00316 |
| 9 | `missing_cat_ratio` | 0.05142 | -0.00448 | `last_prod_repeat_count` | 0.00273 |
| 10 | `n_carts` | 0.04690 | +0.01438 | `cart_to_view_ratio` | 0.00267 |
| 11 | `prefix_duration_sec` | 0.04465 | +0.00853 | `cart_decay_1800s` | 0.00244 |
| 12 | `cart_decay_300s` | 0.04266 | +0.01216 | `cart_decay_300s` | 0.00206 |

## 3. EASP-Net Adaptive Gate & Tree Entropy Across Completion Stages

| Stage | Sequence Gate `g` | Behavioural Summary Gate `1-g` | Mean Tree Routing Entropy |
|---|---:|---:|---:|
| 20% | 0.5239 | 0.4761 | 0.0675 |
| 40% | 0.5017 | 0.4983 | 0.0602 |
| 60% | 0.4937 | 0.5063 | 0.0582 |
| 80% | 0.4817 | 0.5183 | 0.0595 |

## 4. Local Explanation & Counterfactual Sample Summary
- **Session `353600697_6` (true=1, ratio=0.2, k=6):** LightGBM `p=0.463` (Uncertain / Moderate Likelihood); EASP-Net `p=0.372` (`g_seq=0.64`); Top drivers: `std_nonzero_price` (+0.179), `hour_sin` (+0.162), `category_entropy` (+0.080).
  - *Verified Counterfactual:* Observe 1 focal-product add-to-cart action (view -> cart) → `p: 0.463 -> 0.832` (crosses threshold=True).
- **Session `512414092_5` (true=1, ratio=0.6, k=3):** LightGBM `p=0.880` (High Purchase Likelihood); EASP-Net `p=0.724` (`g_seq=0.28`); Top drivers: `n_carts` (+0.325), `cart_decay_300s` (+0.270), `cart_to_view_ratio` (+0.255).
- **Session `512876729_2` (true=1, ratio=0.6, k=18):** LightGBM `p=0.567` (Uncertain / Moderate Likelihood); EASP-Net `p=0.566` (`g_seq=0.45`); Top drivers: `prefix_duration_sec` (+0.153), `category_entropy` (+0.105), `std_nonzero_price` (+0.086).
  - *Verified Counterfactual:* Observe 1 focal-product add-to-cart action (view -> cart) → `p: 0.567 -> 0.824` (crosses threshold=True).

> **Causation Caveat:** All SHAP, permutation, and perturbation scores measure model sensitivity to observed features and do not prove real-world causal purchase drivers.