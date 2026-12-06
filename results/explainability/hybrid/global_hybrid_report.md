# Phase 5: Global Hybrid Explainability Report (`hybrid_easp_lgbm`)

**Scope:** Unified Hybrid `hybrid_easp_lgbm` explanation (exact log-odds linear fusion w_easp * logit(p_easp) + w_lgbm * logit(p_lgbm) combining EASPNetV2 Integrated Gradients and OptLightGBM_v2 TreeSHAP)
**Dataset Split:** Strictly `val` (`n=24` stratified sequences across `20/40/60/80%`, **zero test data touched**).

## 1. Component & Stream Balance
- **Mean Hybrid Event-Stream Share (`|Sum Events|` / total):** `2.90%`
- **Mean Hybrid Tabular-Stream Share (`|Sum Tabular|` / total):** `97.10%`
- **EASP-Net Internal Adaptive Gate Sequence Weight (mean):** `59.72%`
- **Component Logit Delta Share:** EASP-Net = `25.72%`, LightGBM = `74.28%`

## 2. Top 15 Global Features (`mean |Phi_feat|`)

| Rank | Feature | Mean `|Hybrid|` | EASP Weighted (0.15) | LightGBM Weighted (0.85) | Mean Signed |
|---:|---|---:|---:|---:|---:|
| 1 | `hour_sin` | 0.17039 | 0.03284 | 0.13755 | +0.00271 |
| 2 | `prior_brand_last` | 0.16054 | 0.01550 | 0.14587 | -0.02437 |
| 3 | `std_nonzero_price` | 0.09804 | 0.01985 | 0.08177 | +0.00018 |
| 4 | `category_entropy` | 0.08975 | 0.02199 | 0.06776 | +0.01505 |
| 5 | `price_cv` | 0.08034 | 0.01157 | 0.06949 | -0.02184 |
| 6 | `last_prod_repeat_count` | 0.06189 | 0.01371 | 0.04817 | +0.01987 |
| 7 | `cart_to_view_ratio` | 0.05297 | 0.00031 | 0.05266 | +0.01217 |
| 8 | `prior_cat_l2_last` | 0.05102 | 0.00349 | 0.04760 | +0.00545 |
| 9 | `max_product_repeat_count` | 0.04927 | 0.01654 | 0.03273 | +0.02043 |
| 10 | `hour_cos` | 0.04559 | 0.01255 | 0.03458 | +0.00898 |
| 11 | `last_cart_rel_pos` | 0.04286 | 0.00228 | 0.04058 | +0.01272 |
| 12 | `prefix_duration_sec` | 0.03844 | 0.00727 | 0.03117 | +0.00533 |
| 13 | `max_nonzero_price` | 0.03790 | 0.00956 | 0.03107 | +0.00831 |
| 14 | `same_prod_v_to_v` | 0.03423 | 0.01595 | 0.01828 | -0.00896 |
| 15 | `day_of_week_sin` | 0.03422 | 0.00219 | 0.03398 | -0.02161 |

## 3. Event-Type Hybrid Attribution Summary

| Event Type | Count | Mean Signed Hybrid Attr | Mean `|Hybrid Attr|` | Positive Share |
|---|---:|---:|---:|---:|
| `cart` | 2 | +0.012868 | 0.012868 | 100.0% |
| `view` | 144 | +0.002209 | 0.008480 | 42.4% |

## 4. Prefix Stage Breakdown

| Stage | Count | Mean Hybrid Prob | Mean EASP Prob | Mean LGBM Prob | Seq Stream Share | EASP Comp Share |
|---|---:|---:|---:|---:|---:|---:|
| 20% | 5 | 0.0744 | 0.0660 | 0.0761 | 3.4% | 22.0% |
| 40% | 7 | 0.1163 | 0.1014 | 0.1196 | 1.7% | 19.9% |
| 60% | 9 | 0.1162 | 0.1125 | 0.1171 | 3.3% | 30.9% |
| 80% | 3 | 0.0571 | 0.0535 | 0.0582 | 3.6% | 29.7% |