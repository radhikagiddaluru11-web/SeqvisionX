# Phase 1: EASP-Net Architecture & Differentiability Inspection Report

**Inspected Checkpoints:**
- Primary Target: `checkpoints/optimization/opt_easp_net_v2.pt` (`EASPNetV2`, `89` features matching `opt_lightgbm_v2` in `feature_schema_v2.json`, `best_tau = 0.7214`)
- Legacy Checkpoint Verified: `checkpoints/proposed/easp_net.pt` (`EASPNet`, `62` features in `ALL_FEATURE_COLS`)
- Phase 10 Checkpoint Verified: `checkpoints/optimization/phase10/p10_easp_net_v3.pt` (`EASPNetV2`, `125` features in `feature_schema_v3.json`)

## 1. Exact Computational Path (Input → Prediction)

1. **Categorical & Continuous Event Encoding (`SequenceEventEncoder`):**
   - `event_ids [B, L]` → `Embedding(3, 8, padding_idx=0)`
   - `cat1_ids [B, L]` → `Embedding(15, 12, padding_idx=0)`
   - `cat2_ids [B, L]` → `Embedding(59, 16, padding_idx=0)`
   - `brand_ids [B, L]` → `Embedding(302, 16, padding_idx=0)`
   - `cont_feats [B, L, 4]` (`[log1p(price), is_zero_price, log1p(dt), log1p(prod_cum_freq)]`) → `ReLU(Linear(4, 12))`
   - Concatenation (`[B, L, 64]`) → `Linear(64, 64) → LayerNorm → GELU → Dropout` (`dropout` disabled in `eval()`).
2. **Causal Recurrent Backbone & Masked Attention (`GRU` + `MaskedTemporalAttention`):**
   - `pack_padded_sequence(x, lengths=mask.sum(1))` → single-layer `GRU(64, 64)` → `pad_packed_sequence`
   - Masked additive attention (`Linear → Tanh → Linear`, `scores.masked_fill(~mask, -1e9)`) → `alpha [B, L]` and `attn_pool [B, 64]`, concatenated with `last_valid_hidden(h, mask)` → `seq_proj → h_seq [B, 64]`.
3. **Residual Tabular Branch:** `tabular [B, 89]` (RobustScaler-normalized, clipped `[-20, 20]`, `completion_ratio` excluded) → `tab_norm(tab_skip(tabular) + tab_mlp(tabular))` → `h_tab [B, 64]`.
4. **Prefix-Length Adaptive Gate:** `g = sigmoid(Linear([h_seq, h_tab, log1p(k)/log1p(50)]))`, `u = g * h_seq + (1 - g) * h_tab`.
5. **Dual Readout Head (`EASPNetV2`):**
   - `logits = direct_linear([u, tabular]) + 0.5 * DifferentiableTreeHead(bottleneck(u), tau)` (`4` depth-3 trees, `8` leaves/tree).

## 2. Differentiability, Padding & Autograd Findings (Observed on CPU)

- **CPU `eval()` Backward Support:** Verified empirically on `opt_easp_net_v2.pt` (`model.eval()`): `out['logits'].sum().backward()` succeeds cleanly on CPU without cuDNN RNN restrictions.
- **Discrete Lookup Handling:** Token IDs (`int64`) are non-differentiable before `nn.Embedding`; therefore Integrated Gradients operates rigorously in the continuous **post-embedding categorical + continuous per-step + tabular space** `(e_ev, e_c1, e_c2, e_br, cont_feats, tabular)` via temporary non-invasive `register_forward_hook` interpolation inside `model.forward()`, preserving 100% of original model code and checkpoints.
- **Padding & Mask Invariance Verified:** Verified `padding_idx=0` embeddings have exact zero norm (`[0.0, 0.0, 0.0, 0.0]`) and padded positions `t >= k_eff` produce exact `0.0` gradients (`cont.grad[0, k_eff:].abs().sum() == 0.0`).
