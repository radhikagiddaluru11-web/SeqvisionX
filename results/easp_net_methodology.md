# Stage 2: EASP-Net Methodology — Explainable Adaptive Sequence Prediction Network

**Status:** Proposed Research Hypothesis (to be validated through controlled ablations against baselines, pure sequence models, and `SeqDT` in Stages 5–8).

---

## 1. Scientific Positioning & Relation to Prior Neural Trees

Prior neural decision tree architectures—Soft Decision Trees (`SDT`, Frosst & Hinton `[P30]`), Deep Neural Decision Trees (`DNDT`, Yang et al. `[P31]`), Adaptive Neural Trees (`ANT`, `[A4]`), Neural-Backed Decision Trees (`NBDT`, `[A3]`), `SDTR` (`[P27]`), and `NODE` (`[P29]`)—demonstrate how differentiable trees can unify representation learning with hierarchical routing. However, as highlighted by Li et al. (2025, IEEE TNNLS `[P26]`):
1. Almost all existing neural trees target **static tabular** or **vision** inputs rather than **variable-length e-commerce event sequences**.
2. `DNDT` (`[P31]`) suffers $\mathcal{O}(k^D)$ Kronecker scaling in feature count $D$, while oblique trees (`SDT` `[P30]`) lose interpretability when splits mix dense opaque hidden dimensions.
3. Conversely, pure clickstream neural hybrids (`Click2Buy Time` `[P03]`, `VMD-PSO-LSTM` `[P13]`) lack hierarchical decision-path structure and native tree-routing transparency.

**Research Hypothesis (`EASP-Net`):** On variable-length, imbalanced partial clickstreams ($20\%$–$80\%$), combining (1) a causal sequential encoder with interpretable event-level attention, (2) a prefix-length-conditioned adaptive gate fusing sequential and tabular behavioural features, and (3) a shallow low-entropy differentiable decision tree head over a compact, human-grounded concept/feature bottleneck improves PR-AUC over standalone interpretable trees while preserving traceable event- and path-level explanations.

---

## 2. Architecture Diagram

```
Chronological Prefix S_{1:k}                  Prefix Behavioural Summary z_tab ∈ R^{d_tab}
  [(e_t, c_t, b_t, p_t, Δτ_t)]_{t=1..k}         (recency, counts, transitions, price trends)
            │                                                   │
            ▼                                                   ▼
  [Event + Category + Price + Δτ Embeddings]          [LayerNorm + Residual MLP]
            │                                                   │
            ▼                                                   │
  [Causal Sequence Encoder: GRU or Transformer]                 │
     → hidden states H ∈ R^{k × d_h}                            │
            │                                                   │
            ▼                                                   │
  [Temporal Attention Pooling] ──► α ∈ Δ^{k-1} (event weights)  │
            │                                                   │
            ▼                                                   ▼
          h_seq ∈ R^{d_h}                                 h_tab ∈ R^{d_f}
            └──────────────► [Prefix-Aware Adaptive Gate g(h_seq, h_tab, log(1+k))] ◄──┘
                                                │
                                                ▼
                                     u ∈ R^{d_f} (fused representation)
                                                │
                                    [Bottleneck Projection + Core Concepts]
                                                │
                                                ▼
                         [Shallow Differentiable Decision Tree Head (M trees, depth D)]
                           • Sparse/low-temperature sigmoid routing p_{m,n}(c)
                           • Path-entropy & load-balance regularization
                                                │
                                                ▼
                                    Purchase Probability ŷ ∈ (0, 1)
                                                │
                     ┌──────────────────────────┴──────────────────────────┐
                     ▼                                                     ▼
       Event Attribution (α_t + TimeSHAP check)          Tree-Path Trace + Feature SHAP
```

---

## 3. Mathematical Formulation

### 3.1 Inputs and Dimensions (CPU-Friendly Sizing for 8 GB RAM)
- **Sequential input:** Padded batch of pre-purchase prefixes $S_{1:k}$ up to $L_{\max} = 50$ most recent observed events (covering $>99\%$ of REES46 sessions since P99 session length is 35; longer histories are summarized in $z_{\text{tab}}$):
  - Categorical embeddings: `event_type` ($d_e=8$), `top_category` ($d_c=16$), `brand_bucket` ($d_b=16$).
  - Continuous per-event vector: `log1p(price)`, `price_vs_prefix_mean`, `log1p(Δτ_t)`, `pos_ratio_in_prefix` ($d_{\text{num}}=4$).
  - Per-step token vector $x_t \in \mathbb{R}^{44}$, projected to $d_{\text{model}} = 64$.
- **Tabular behavioural input:** $z_{\text{tab}} \in \mathbb{R}^{d_{\text{tab}}}$ ($d_{\text{tab}} \approx 25$–$35$ prefix-safe features, scaled strictly using train-split statistics).

### 3.2 Causal Sequence Encoder ($f_{\text{seq}}$)
Two interchangeable backbones (benchmarked in ablations):
- **Default Lightweight Causal GRU:** 2-layer unidirectional GRU ($d_h = 64$, dropout $0.2$) producing $H = [h_1, \dots, h_k] \in \mathbb{R}^{k \times d_h}$ with padding mask $m_t \in \{0, 1\}$.
- **Transformer Variant:** 2-layer causal self-attention encoder ($d_{\text{model}}=64$, 4 heads, sinusoidal/learned positional encoding, causal mask + padding mask).

**Masked Temporal Attention Pooling:**
$$s_t = w_a^\top \tanh(W_a h_t + b_a), \qquad \alpha_t = \frac{m_t \exp(s_t)}{\sum_{j=1}^k m_j \exp(s_j)}, \qquad h_{\text{seq}} = \sum_{t=1}^{k} \alpha_t h_t \in \mathbb{R}^{d_h}$$

### 3.3 Tabular Residual Encoder & Prefix-Aware Adaptive Fusion
$$h_{\text{tab}} = \text{LayerNorm}\!\left(W_2 \,\text{GELU}(W_1 z_{\text{tab}} + b_1) + b_2\right) \in \mathbb{R}^{d_f}, \quad d_f = 64$$
Let $\tilde{h}_{\text{seq}} = \text{LayerNorm}(W_s h_{\text{seq}} + b_s) \in \mathbb{R}^{d_f}$ and normalized log-length $\tilde{\ell} = \frac{\log(1+k)}{\log(1+L_{\max})}$. The adaptive fusion gate is:
$$g = \sigma\!\left(W_g [\tilde{h}_{\text{seq}} \,\|\, h_{\text{tab}} \,\|\, \tilde{\ell}] + b_g\right) \in (0, 1)^{d_f}, \qquad u = g \odot \tilde{h}_{\text{seq}} + (1 - g) \odot h_{\text{tab}}$$
*Why prefix-aware gating matters:* At 20% completion (often $k=1$–$2$ events), $\tilde{h}_{\text{seq}}$ has limited trajectory context, allowing $g$ to lean on $h_{\text{tab}}$; at 60%–80% completion, $g$ can shift weight dynamically toward sequential transition representations. (Ablation checks whether removing $g$ or $\tilde{\ell}$ degrades early-stage PR-AUC.)

### 3.4 Interpretable Differentiable Decision Tree Head
To avoid the $\mathcal{O}(k^D)$ blowup of DNDT (`[P31]`) and keep trees shallow and traceable:
1. Form a compact interpretable bottleneck $c = \text{LayerNorm}(W_c u + b_c) \in \mathbb{R}^{d_c}$ ($d_c = 16$).
2. Use $M$ shallow soft binary trees ($M \in \{1, 4, 8\}$, depth $D = 3$, i.e. $7$ internal nodes and $8$ leaves per tree).
3. Each internal node $n$ in tree $m$ computes routing probability with temperature $\tau > 0$ (annealed from $\tau=1.0 \to 0.25$ during training):
   $$p_{m,n}(c) = \sigma\!\left(\frac{w_{m,n}^\top c + b_{m,n}}{\tau}\right)$$
   where $w_{m,n}$ is encouraged to be sparse via $L_1$ regularization so each node splits on only a few bottleneck dimensions.
4. Leaf $\ell \in \{1, \dots, 2^D\}$ reaches probability $P_m(\ell \mid c) = \prod_{n \in \mathcal{A}(\ell)} p_{m,n}(c)^{r_{n,\ell}}(1-p_{m,n}(c))^{1-r_{n,\ell}}$ where $r_{n,\ell}=1$ if leaf $\ell$ is in the left subtree of $n$.
5. Leaf log-odds $q_{m,\ell} \in \mathbb{R}$ yield prediction:
   $$\hat{y} = \sigma\!\left(\frac{1}{M} \sum_{m=1}^{M} \sum_{\ell=1}^{2^D} P_m(\ell \mid c)\, q_{m,\ell}\right)$$

---

## 4. Training Objective, Loss Function & Optimization

1. **Classification Loss ($\mathcal{L}_{\text{cls}}$):** Class-weighted Focal Binary Cross-Entropy (handling ~7:1 to 15:1 imbalance without oversampling synthetic sequences):
   $$\mathcal{L}_{\text{cls}}(y, \hat{y}) = -\alpha_y (1 - p_t)^\gamma \log(p_t), \quad p_t = y\hat{y} + (1-y)(1-\hat{y}), \quad \gamma \in [0, 2]$$
2. **Routing Entropy Regularizer ($\mathcal{L}_{\text{ent}}$, inspired by SDTR `[P27]`):**
   $$\mathcal{L}_{\text{ent}} = -\frac{1}{M \cdot 2^D} \sum_{m, \ell} P_m(\ell \mid c) \log(P_m(\ell \mid c) + \epsilon)$$
   Encourages sharp, deterministic leaf assignments at convergence so dominant root-to-leaf paths explain individual predictions.
3. **Tree-Split Balance Regularizer ($\mathcal{L}_{\text{bal}}$, Frosst & Hinton `[P30]`):** Prevents dead subtrees by encouraging mean batch routing at each node toward $0.5$ with exponentially decaying depth weight $2^{-d(n)}$.
4. **Sparsity Penalty:** $\lambda_1 \|W_{\text{node}}\|_1$ on tree routing weights.
5. **Total Objective:**
   $$\mathcal{L} = \mathcal{L}_{\text{cls}} + \lambda_{\text{ent}} \mathcal{L}_{\text{ent}} + \lambda_{\text{bal}} \mathcal{L}_{\text{bal}} + \lambda_1 \|W_{\text{node}}\|_1$$
6. **Optimization (CPU-feasible):** AdamW (`lr=1e-3`, `weight_decay=1e-4`), CosineAnnealingLR, gradient clipping (`1.0`), batch size `256`–`512`, early stopping on **Validation PR-AUC**, fixed seeds `{42, 123, 2025}`.
7. **Complexity:** ~50K–120K parameters total; trains on CPU (`torch` on 8 logical cores) in minutes per epoch on 200K–500K prefix samples.

---

## 5. Explainability Module & Required Ablations

### 5.1 Multi-Granularity Explainability
1. **Event-Level Attribution:** Attention weights $\alpha_1, \dots, \alpha_k$ plus **leave-one-event-out / TimeSHAP perturbation verification** (`[P19]`) measuring $\Delta \hat{y}_t$ when masking event $t$ to verify attention faithfulness.
2. **Feature-Level Attribution:** `GradientSHAP` / `KernelSHAP` over $z_{\text{tab}}$ and fused gate $g$ contributions.
3. **Decision-Tree Path Trace:** Dominant path $\ell^* = \arg\max_\ell P_m(\ell \mid c)$, path probability confidence, and average routing entropy (`[P27]`).

### 5.2 Mandatory Ablation Studies (Stage 8)
To avoid claiming unearned novelty, every architectural component must earn its place empirically:
1. **No Sequence Branch** (Tabular MLP + DiffTree head only) vs full EASP-Net.
2. **No Tabular Branch** (GRU/Transformer + DiffTree head only) vs full EASP-Net.
3. **Concatenation vs. Adaptive Gate $g$** (testing whether prefix-aware gating improves early 20%/40% stages).
4. **Standard Linear Head vs. Differentiable Tree Head** (measuring whether the tree head retains or improves PR-AUC while adding path interpretability).
5. **GRU Backbone vs. Causal Transformer Backbone**.
6. **Focal Loss / Class Weighting vs. Unweighted BCE**.
