# Standalone SHAP Explainability Report — `opt_lightgbm_v2`

**Model Identifier:** `opt_lightgbm_v2` | **Features:** `89` (`feature_schema_v2.json`)
**Scope Notice:** **LightGBM-component explanation only** (exact TreeSHAP over standalone `opt_lightgbm_v2`, not a complete hybrid EASP-Net or multi-model ensemble explanation).
**Validation Split Used:** `val` (`n=2000` balanced across `20%/40%/60%/80%`, **zero test data accessed**)
**Output Space & Base Value:** Log-odds (`margin`) space | Base value = `-2.533881` (prior probability = `7.35%`)
**Additivity Error (Max |`base + sum(SHAP) - margin`|):** `1.377e-14` | Probability error: `3.109e-15`

## 1. Top 20 Global Features by Mean |SHAP| (`val`)

| Rank | Feature | Mean |SHAP| | Mean Signed SHAP | Positive Share |
|---:|---|---:|---:|---:|
| 1 | `prior_brand_last` | 0.18286 | +0.01124 | 56.7% |
| 2 | `hour_sin` | 0.17121 | -0.01045 | 52.3% |
| 3 | `std_nonzero_price` | 0.09625 | -0.00275 | 56.5% |
| 4 | `price_cv` | 0.09010 | -0.00843 | 54.4% |
| 5 | `category_entropy` | 0.08237 | +0.00045 | 76.1% |
| 6 | `prior_cat_l2_last` | 0.06151 | +0.00124 | 42.6% |
| 7 | `last_prod_repeat_count` | 0.05786 | +0.00045 | 30.9% |
| 8 | `hour_cos` | 0.05163 | -0.00186 | 67.7% |
| 9 | `max_nonzero_price` | 0.04470 | -0.00286 | 46.0% |
| 10 | `cart_to_view_ratio` | 0.04448 | -0.00625 | 3.6% |
| 11 | `day_of_week_sin` | 0.04439 | -0.01519 | 39.8% |
| 12 | `last_brand_id` | 0.04326 | +0.00725 | 58.0% |
| 13 | `mean_nonzero_price` | 0.03765 | -0.00468 | 55.8% |
| 14 | `last_price_vs_mean_ratio` | 0.03384 | -0.00266 | 64.9% |
| 15 | `prefix_duration_sec` | 0.03360 | +0.00099 | 29.6% |
| 16 | `last_cart_rel_pos` | 0.03263 | -0.00309 | 3.5% |
| 17 | `last_price` | 0.03034 | -0.00175 | 64.6% |
| 18 | `max_product_repeat_count` | 0.02643 | -0.00037 | 22.6% |
| 19 | `late_prod_revisit_ratio` | 0.02611 | -0.00320 | 32.6% |
| 20 | `first_inter_event_sec` | 0.02347 | -0.00292 | 38.2% |

## 2. Top-5 Global Drivers Across Early Completion Stages (`20% / 40% / 60% / 80%`)

- **20% Completion:** `prior_brand_last` (0.1996), `hour_sin` (0.1804), `std_nonzero_price` (0.0880), `price_cv` (0.0834), `prior_cat_l2_last` (0.0669)
- **40% Completion:** `prior_brand_last` (0.1901), `hour_sin` (0.1710), `std_nonzero_price` (0.0912), `price_cv` (0.0885), `category_entropy` (0.0815)
- **60% Completion:** `prior_brand_last` (0.1791), `hour_sin` (0.1643), `std_nonzero_price` (0.0995), `price_cv` (0.0908), `category_entropy` (0.0881)
- **80% Completion:** `hour_sin` (0.1691), `prior_brand_last` (0.1626), `std_nonzero_price` (0.1062), `category_entropy` (0.0989), `price_cv` (0.0978)

## 3. Local Validation Prediction Explanations & Waterfalls

### high_confidence_buyer (true=1, stage=60%)
- **Model:** `opt_lightgbm_v2` (LightGBM-component explanation (not a complete hybrid EASP-Net or ensemble explanation))
- **Predicted Purchase Probability:** `0.5987` (`Moderate-High Purchase Likelihood`) | **SHAP Base Value:** `-2.5339`
- **Top 5 Positive Contributors:** `cart_to_view_ratio`=1.0 (`+0.5765`), `last_cart_rel_pos`=1.0 (`+0.5111`), `prior_brand_last`=0.141495 (`+0.1951`), `cart_to_view_decay_60s`=2.606661 (`+0.1804`), `hour_sin`=0.700909 (`+0.1549`)
- **Top 5 Negative Contributors:** `product_exploration_diversity`=0.333333 (`-0.0326`), `dwell_acceleration`=0.15 (`-0.0320`), `prefix_duration_sec`=21.0 (`-0.0229`), `last_inter_event_sec`=2.0 (`-0.0111`), `n_unique_products`=1.0 (`-0.0101`)

### near_threshold_session (true=0, stage=80%)
- **Model:** `opt_lightgbm_v2` (LightGBM-component explanation (not a complete hybrid EASP-Net or ensemble explanation))
- **Predicted Purchase Probability:** `0.4959` (`Moderate-High Purchase Likelihood`) | **SHAP Base Value:** `-2.5339`
- **Top 5 Positive Contributors:** `cart_to_view_ratio`=1.5 (`+0.5796`), `last_cart_rel_pos`=1.0 (`+0.4985`), `prior_brand_last`=0.127569 (`+0.1991`), `cart_to_view_decay_60s`=3.375517 (`+0.1817`), `cart_decay_60s`=2.886736 (`+0.1617`)
- **Top 5 Negative Contributors:** `hour_cos`=0.908143 (`-0.4175`), `dwell_acceleration`=0.3 (`-0.0392`), `prefix_duration_sec`=13.0 (`-0.0187`), `day_of_week_cos`=0.62349 (`-0.0164`), `n_unique_products`=1.0 (`-0.0152`)

### low_likelihood_browser (true=0, stage=60%)
- **Model:** `opt_lightgbm_v2` (LightGBM-component explanation (not a complete hybrid EASP-Net or ensemble explanation))
- **Predicted Purchase Probability:** `0.0125` (`Low Purchase Likelihood`) | **SHAP Base Value:** `-2.5339`
- **Top 5 Positive Contributors:** `last_price`=30.860001 (`+0.0304`), `n_unique_products`=9.0 (`+0.0286`), `prefix_duration_sec`=625.0 (`+0.0208`), `day_of_week_sin`=-0.974928 (`+0.0177`), `view_decay_1800s`=9.546581 (`+0.0175`)
- **Top 5 Negative Contributors:** `category_entropy`=2.251629 (`-0.3454`), `hour_sin`=-0.999657 (`-0.2759`), `prior_brand_last`=0.060648 (`-0.1867`), `std_nonzero_price`=542.117798 (`-0.1810`), `max_nonzero_price`=1700.47998 (`-0.1542`)

> **Caveat:** Feature attributions reflect statistical association learned from historical REES46 clickstreams, not direct causal proof; unobserved external factors (discounts, stock, offline intent) may also drive purchases.
