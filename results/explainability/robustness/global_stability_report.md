# Phase 11.6: Global Hybrid Explanation Stability Report (`N=1000` Validation Prefixes)

## 1. Global Rank Stability Across Baselines, Subsets & Prefix Stages

| Comparison | Spearman Rank Corr (`rho`) | Top-5 Overlap | Top-10 Overlap |
|---|---:|---:|---:|
| `split_half_A_vs_B` | 0.99823 | 5/5 (100%) | 10/10 (100%) |
| `short_k_le_4_vs_long_k_gt_4` | 0.96759 | 5/5 (100%) | 9/10 (90%) |
| `stage_20_vs_80` | 0.94382 | 3/5 (60%) | 6/10 (60%) |
| `stage_40_vs_80` | 0.98030 | 3/5 (60%) | 8/10 (80%) |
| `stage_60_vs_80` | 0.98815 | 3/5 (60%) | 8/10 (80%) |
| `baseline_padding_aware_vs_native` | 0.99308 | 5/5 (100%) | 10/10 (100%) |
| `baseline_zero_vs_native` | 0.99279 | 5/5 (100%) | 10/10 (100%) |
| `baseline_shared_ref_vs_native` | 0.96018 | 4/5 (80%) | 7/10 (70%) |

## 2. Top 20 Global Features (`mean |Phi_feat|`, Native Baseline, `N=1,000`)

| Rank | Feature | Mean `|Attr|` | Mean Signed | Native (`n=300`) | Shared Ref | Zero IG | `20%` Stage | `80%` Stage | Max Base Shift |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `hour_sin` | 0.17661 | +0.00723 | #1 | #1 | #1 | #1 | #1 | ±0 |
| 2 | `prior_brand_last` | 0.16197 | +0.02387 | #2 | #2 | #2 | #2 | #2 | ±0 |
| 3 | `std_nonzero_price` | 0.09756 | +0.01176 | #3 | #4 | #3 | #3 | #4 | ±1 |
| 4 | `category_entropy` | 0.09131 | +0.00899 | #5 | #13 | #5 | #5 | #7 | ±8 |
| 5 | `price_cv` | 0.09060 | +0.00005 | #4 | #5 | #4 | #4 | #6 | ±1 |
| 6 | `last_prod_repeat_count` | 0.07770 | +0.01980 | #6 | #7 | #6 | #7 | #5 | ±1 |
| 7 | `cart_to_view_ratio` | 0.06696 | +0.02749 | #7 | #12 | #7 | #16 | #3 | ±5 |
| 8 | `hour_cos` | 0.05414 | +0.00339 | #11 | #15 | #11 | #6 | #12 | ±4 |
| 9 | `last_cart_rel_pos` | 0.05353 | +0.02393 | #8 | #16 | #8 | #20 | #8 | ±8 |
| 10 | `prior_cat_l2_last` | 0.05281 | +0.00447 | #9 | #6 | #9 | #8 | #11 | ±3 |
| 11 | `max_product_repeat_count` | 0.04782 | +0.01653 | #10 | #9 | #10 | #14 | #9 | ±1 |
| 12 | `day_of_week_sin` | 0.04493 | -0.00281 | #13 | #3 | #14 | #10 | #15 | ±11 |
| 13 | `max_nonzero_price` | 0.04415 | +0.00248 | #14 | #8 | #12 | #9 | #14 | ±6 |
| 14 | `mean_nonzero_price` | 0.04291 | +0.00121 | #12 | #11 | #13 | #11 | #13 | ±2 |
| 15 | `prefix_duration_sec` | 0.03934 | +0.00897 | #16 | #10 | #16 | #15 | #10 | ±6 |
| 16 | `last_price` | 0.03862 | +0.00465 | #15 | #18 | #17 | #13 | #16 | ±3 |
| 17 | `last_brand_id` | 0.03588 | +0.00945 | #18 | #14 | #18 | #12 | #20 | ±4 |
| 18 | `same_prod_v_to_v` | 0.03401 | -0.00473 | #17 | #20 | #15 | #17 | #17 | ±5 |
| 19 | `last_price_vs_mean_ratio` | 0.03005 | -0.00183 | #19 | #17 | #19 | #19 | #21 | ±2 |
| 20 | `late_prod_revisit_ratio` | 0.02990 | +0.00462 | #20 | #26 | #22 | #21 | #19 | ±6 |

## 3. Stability Classification
- **Consistently Dominant Features:** `hour_sin`, `prior_brand_last`, `std_nonzero_price`, `price_cv`, `last_prod_repeat_count`, `hour_cos`, `prior_cat_l2_last`, `max_product_repeat_count`
- **Baseline-Sensitive Features (`shift >= 8`):** `category_entropy`, `last_cart_rel_pos`, `day_of_week_sin`, `brand_switch_rate`
- **Scope Caveat:** Importance rankings characterize statistical sensitivity on the REES46 validation distribution and should not be claimed as universal e-commerce importance across external domains.