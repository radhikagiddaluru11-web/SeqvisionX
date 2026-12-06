# Phase 6: Individual Sequence IG Explanation Report — `opt_easp_net_v2`

**Scope Label:** **EASP-Net Neural Sequence + Tabular Explanation** (`EASPNetV2`, not hybrid ensemble)
**Validation Session:** `458133649_1` (True Target: `1`, Stage: `80%`, `k=8`)
**Predicted Probability:** `0.3689` (`logit=-0.5370`) | **Baseline Prob (`train_reference`):** `0.0497`
**Adaptive Gate Balance:** Sequence branch = `58.1%`, Tabular branch = `41.9%`
**Completeness Error (`100` steps):** `3.398e-05`

## Event-Level Attributions (Observed Prefix Only, `1..k`)

| Pos | Event | Cat L1 | Cat L2 | Brand | Price | Δt (s) | Attn `α` | Total Attr | Pos | Neg | Rel Share |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `view` | electronics | smartphone | honor | 218.77 | 0.0 | 0.1134 | +0.01840 | +0.01840 | +0.00000 | +4.6% |
| 2 | `view` | electronics | smartphone | honor | 218.77 | 7.0 | 0.2854 | -0.01881 | +0.00000 | -0.01881 | -4.7% |
| 3 | `view` | electronics | smartphone | honor | 218.77 | 131.0 | 0.2964 | -0.03654 | +0.00000 | -0.03654 | -9.1% |
| 4 | `view` | electronics | smartphone | honor | 128.68 | 19.0 | 0.3016 | -0.02765 | +0.00000 | -0.02765 | -6.9% |
| 5 | `view` | electronics | smartphone | huawei | 152.05 | 19.0 | 0.0022 | +0.02397 | +0.02397 | +0.00000 | +6.0% |
| 6 | `view` | electronics | smartphone | huawei | 164.91 | 94.0 | 0.0004 | +0.03305 | +0.03305 | +0.00000 | +8.3% |
| 7 | `view` | electronics | smartphone | huawei | 164.91 | 56.0 | 0.0002 | +0.06099 | +0.06099 | +0.00000 | +15.2% |
| 8 | `cart` | electronics | smartphone | huawei | 164.91 | 81.0 | 0.0003 | +0.18099 | +0.18099 | +0.00000 | +45.2% |

## Top Positive & Negative Tabular Features (IG)

- **(+)** `cart_mean_price` (scaled=20.000): `+0.67467`
- **(+)** `prior_event_combo_last` (scaled=10.557): `+0.52094`
- **(+)** `last2_cart_count` (scaled=1.000): `+0.17042`
- **(+)** `last_cart_rel_pos` (scaled=1.500): `+0.12736`
- **(+)** `is_last_cart_on_repeat_prod` (scaled=1.000): `+0.12119`
- **(-)** `hour_sin` (scaled=-0.481): `-0.20186`
- **(-)** `cart_to_view_decay_60s` (scaled=2.166): `-0.11832`
- **(-)** `cart_prod_cum_freq_max` (scaled=3.000): `-0.10982`
- **(-)** `same_prod_v_to_v` (scaled=1.000): `-0.09187`
- **(-)** `product_exploration_diversity` (scaled=-0.675): `-0.07427`

> **Caveat:** EASP-Net Integrated Gradients attributions quantify sensitivity of this neural-tree model's output along a baseline-to-input straight-line path in embedding and scaled tabular space; they reflect learned statistical associations rather than causal purchase triggers and are conditional on the chosen reference baseline.
