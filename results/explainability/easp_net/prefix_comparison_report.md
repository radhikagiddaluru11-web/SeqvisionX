# Phase 4: Prefix-Level Integrated Gradients Analysis (`opt_easp_net_v2`)

**Validation Session:** `458133649_1` | **True Target:** `1` | **Primary Baseline:** `train_reference` vs `padding_aware_median`

| Stage | Prefix Len (`k`) | Pred Prob | Pred Logit | Pos Event Sum | Neg Event Sum | Shared-Prefix Cosine vs Prev | Cross-Baseline Cosine | Most Influential Events |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 20% | 2 | 0.0478 | -2.9924 | +0.0844 | -0.1054 | — | -0.999 | #1 `view` (smartphone, -0.1054); #2 `view` (smartphone, +0.0844) |
| 40% | 4 | 0.0340 | -3.3470 | +0.1208 | -0.2414 | 0.297 | 0.276 | #1 `view` (smartphone, -0.1234); #4 `view` (smartphone, +0.1208); #2 `view` (smartphone, -0.0832) |
| 60% | 6 | 0.0603 | -2.7469 | +0.1654 | -0.3436 | 0.661 | -0.637 | #1 `view` (smartphone, -0.1345); #6 `view` (smartphone, +0.1132); #2 `view` (smartphone, -0.1008) |
| 80% | 8 | 0.3689 | -0.5370 | +0.3174 | -0.0830 | 0.539 | 0.799 | #8 `cart` (smartphone, +0.1810); #7 `view` (smartphone, +0.0610); #3 `view` (smartphone, -0.0365) |

### Distinguishing Model Changes vs Baseline Effects
- Notice `baseline_logit_primary` (`train_reference`) stays identical across `padding_aware_median` vs `train_reference` within fixed `k` (`norm_len` constant along path), while `cross_baseline_event_cosine` directly measures whether event rankings agree when changing the reference baseline.
- Shifts in shared-prefix cosine (`20% -> 40% -> 60% -> 80%`) track genuine contextual re-weighting by the GRU + temporal attention as new `view`/`cart` evidence arrives later in the session.
