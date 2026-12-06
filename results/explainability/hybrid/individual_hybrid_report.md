# Individual Hybrid Explanation Report — Val Session `458133649_1` (80% Prefix, `k=8`)

**Scope:** Unified Hybrid `hybrid_easp_lgbm` explanation (exact log-odds linear fusion w_easp * logit(p_easp) + w_lgbm * logit(p_lgbm) combining EASPNetV2 Integrated Gradients and OptLightGBM_v2 TreeSHAP)
**Observed Sequence:** `view -> view -> view -> view -> view -> view -> view -> cart`
**Predictions:** Hybrid = `0.3697` (`logit=-0.5335`) | EASP-Net = `0.3689` | LightGBM = `0.3699`
**Prediction Tier (`th_acc=0.468`):** `Uncertain / Moderate Likelihood` (Low (Near Decision Boundary))
**Component Logit Shifts (Weighted):** EASP-Net = `+0.3633`, LightGBM = `+1.7009`
**Two-Player Prob Shapley Shifts (vs `p0=0.0693`):** EASP-Net = `+0.0537`, LightGBM = `+0.2467`
**Completeness (`100` steps):** Logit err = `4.640e-06`, Prob recon err = `1.081e-06`

## Observed Events (`1..k`)

| Pos | Event | Cat L2 | Brand | Price | Attention | Hybrid Attr | Pos | Neg | Rel Importance |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `view` | smartphone | honor | 218.77 | 0.1134 | +0.00266 | +0.00266 | +0.00000 | +4.4% |
| 2 | `view` | smartphone | honor | 218.77 | 0.2854 | -0.00288 | +0.00000 | -0.00288 | -4.8% |
| 3 | `view` | smartphone | honor | 218.77 | 0.2964 | -0.00553 | +0.00000 | -0.00553 | -9.2% |
| 4 | `view` | smartphone | honor | 128.68 | 0.3016 | -0.00418 | +0.00000 | -0.00418 | -7.0% |
| 5 | `view` | smartphone | huawei | 152.05 | 0.0022 | +0.00359 | +0.00359 | +0.00000 | +6.0% |
| 6 | `view` | smartphone | huawei | 164.91 | 0.0004 | +0.00494 | +0.00494 | +0.00000 | +8.2% |
| 7 | `view` | smartphone | huawei | 164.91 | 0.0002 | +0.00913 | +0.00913 | +0.00000 | +15.2% |
| 8 | `cart` | smartphone | huawei | 164.91 | 0.0003 | +0.02711 | +0.02711 | +0.00000 | +45.2% |

## Top Positive Hybrid Features

- **`cart_to_view_ratio`** (`val=0.125`): `+0.46012` (EASP=`+0.00109`, LGBM=`+0.45903`)
- **`last_cart_rel_pos`** (`val=1`): `+0.41394` (EASP=`+0.01918`, LGBM=`+0.39477`)
- **`cart_mean_price`** (`val=164.9`): `+0.16828` (EASP=`+0.10161`, LGBM=`+0.06666`)
- **`prior_brand_last`** (`val=0.1242`): `+0.16750` (EASP=`+0.01251`, LGBM=`+0.15499`)
- **`last_prod_repeat_count`** (`val=3`): `+0.15366` (EASP=`+0.01401`, LGBM=`+0.13965`)

## Top Negative Hybrid Features

- **`hour_sin`** (`val=-0.7284`): `-0.16434` (EASP=`-0.03027`, LGBM=`-0.13407`)
- **`same_prod_v_to_v`** (`val=3`): `-0.06778` (EASP=`-0.01372`, LGBM=`-0.05406`)
- **`brand_hhi`** (`val=0.5`): `-0.06256` (EASP=`-0.01017`, LGBM=`-0.05239`)
- **`product_exploration_diversity`** (`val=0.5`): `-0.04827` (EASP=`-0.01125`, LGBM=`-0.03702`)
- **`late_prod_revisit_ratio`** (`val=0`): `-0.03013` (EASP=`-0.00264`, LGBM=`-0.02749`)

> **Limitations:** Attributions decompose the exact hybrid log-odds score into baseline + EASP-Net event-sequence contributions + fused tabular feature contributions (weighted by 0.15 EASP-Net / 0.85 LightGBM). EASP-Net operates in RobustScaler-normalized space from a single train-reference baseline while LightGBM TreeSHAP operates in unscaled split space from the empirical training expectation; furthermore, EASP-Net sequence events and engineered tabular summaries encode overlapping prefix history. All attributions measure statistical sensitivity rather than causal purchase triggers.