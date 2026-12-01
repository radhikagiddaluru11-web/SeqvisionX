# Stage 2: SeqDT Methodology — Decision Tree for Sequences

**Status:** Proposed Interpretable Sequence-Tree Model (to be experimentally compared against CART Decision Tree, Random Forest, XGBoost, LightGBM, GRU, LSTM, and Transformer in Stages 4–8).

---

## 1. Scientific Honesty Assessment: Is `SeqDT` Distinct from a Standard Decision Tree?

A critical pitfall in applied ML research is renaming a standard CART/C4.5 decision tree trained on manually engineered tabular columns as a "novel sequence tree." We draw a strict distinction:

1. **What is *not* novel:** Running `DecisionTreeClassifier` on static session aggregates (`num_views`, `num_carts`, `mean_price`) is simply a standard tabular Decision Tree and is evaluated as **Baseline Model 2**.
2. **What makes `SeqDT` algorithmically distinct:** `SeqDT` operates directly on **ordered variable-length event sequences** $S_{1:k} = [(e_1, a_1, p_1, t_1), \dots, (e_k, a_k, p_k, t_k)]$ using **sequence-native splitting predicates**—specifically **exponentially time-decayed action accumulators**, **ordered $k$-step behavioural transition motifs** with dwell/gap constraints, and **prefix-normalized trajectory trend operators**—coupled with **prefix-stage-aware split regularization** so a single shallow tree generalises across 20%, 40%, 60%, and 80% partial prefixes.
3. **Empirical Falsifiability Criterion:** In Stages 6 and 8, `SeqDT` will be tested head-to-head against (a) a standard Decision Tree on engineered summary features, and (b) XGBoost/LightGBM trained on the *exact same* expanded sequential predicate space. `SeqDT` will only be claimed beneficial if it demonstrates measurable improvements in PR-AUC/F1 over the standard Decision Tree at comparable tree depth/interpretability, or superior stability across completion stages (20%–80%).

---

## 2. Formal Definition

### 2.1 Input Representation
Each observed pre-purchase prefix of length $k \ge 1$ is represented chronologically:
$$S_{1:k} = \left(x_1, x_2, \dots, x_k\right), \quad x_t = \left(e_t, c_t, b_t, p_t, \tau_t\right)$$
where $e_t \in \{\text{view}, \text{cart}\}$ (or canonical event types), $c_t$ is top-level/full category ID, $b_t$ is brand ID, $p_t \ge 0$ is item price, and $\tau_t$ is timestamp with $\tau_1 \le \tau_2 \le \dots \le \tau_k$.

### 2.2 Sequence Encoding & Temporal Predicate Operators
Instead of fixed-position event columns (which break for variable lengths $k$ and partial prefixes), `SeqDT` induces a structured library of **prefix-invariant temporal operators** $\Phi(S_{1:k})$:

1. **Multi-Scale Exponentially Decayed Recency Accumulators:**
   For event type $e \in \{\text{view}, \text{cart}\}$ and decay half-lives $\lambda \in \{60\text{s}, 300\text{s}, 1800\text{s}\}$ relative to cutoff time $\tau_k$:
   $$R_\lambda(e; S_{1:k}) = \sum_{t=1}^{k} \mathbb{I}[e_t = e] \exp\!\left(-\frac{\tau_k - \tau_t}{\lambda}\right)$$
   This captures recent intent momentum smoothly regardless of $k$.
2. **Ordered Transition Motif Indicators & Counts:**
   For ordered pairs $(e_i \to e_j)$ and entity-match relations $\rho \in \{\text{same\_product}, \text{same\_category}, \text{same\_brand}, \text{any}\}$ within lag $m \in \{1, 3\}$ steps:
   $$M_{e_i \to e_j}^{(\rho)}(S_{1:k}) = \sum_{1 \le t_1 < t_2 \le k,\, t_2 - t_1 \le m} \mathbb{I}[e_{t_1}=e_i \land e_{t_2}=e_j \land \rho(t_1, t_2)]$$
   Example: `view -> cart` on the *same product* vs. `cart -> view` on a *different product* (comparison shopping).
3. **Trajectory & Acceleration Operators (Early vs. Late Prefix Splits):**
   Partition $S_{1:k}$ at midpoint $k/2$ into $S_{\text{early}}$ and $S_{\text{late}}$ (for $k \ge 2$):
   - Price focus shift: $\Delta \sigma_p = \text{std}(p_{\text{late}}) - \text{std}(p_{\text{early}})$ and $\Delta \bar{p} = \bar{p}_{\text{late}} - \bar{p}_{\text{early}}$.
   - Dwell-time acceleration: $\Delta \bar{\delta} = \bar{\delta}_{\text{late}} / (\bar{\delta}_{\text{early}} + \epsilon)$, where $\delta_t = \tau_{t} - \tau_{t-1}$.
   - Category/product revisitation ratio: fraction of late-prefix events targeting an already-seen product/category.

### 2.3 Tree Splitting Strategy & Imbalance Handling
At internal node $v$ containing sample subset $\mathcal{D}_v$:
- Candidate thresholds $\theta$ on predicate $f \in \Phi(S_{1:k})$ are scored by **class-weighted Gini impurity reduction** (or weighted information gain) with positive-class weight $w_+ = \frac{N_-}{N_+}$ (tuned on Validation):
  $$\Delta I(v; f, \theta) = I_w(\mathcal{D}_v) - \frac{W_L}{W_v} I_w(\mathcal{D}_L) - \frac{W_R}{W_v} I_w(\mathcal{D}_R)$$
- **Prefix-Balanced Split Evaluation:** When trained jointly across partial completion stages $\{20\%, 40\%, 60\%, 80\%\}$, sample weights normalize across completion buckets so short 20% prefixes and longer 80% prefixes contribute equally to split selection.
- **Regularization:** Constrained `max_depth` $\in [4, 10]$, `min_samples_leaf` $\ge 50$, and cost-complexity pruning ($\alpha_{\text{ccp}}$) tuned on Validation PR-AUC to prevent overfitting rare noisy paths.

### 2.4 Handling Variable-Length and Partial Sequences
- All operators in $\Phi(S_{1:k})$ are defined for any $k \ge 1$ (with safe fallbacks when $k=1$, e.g. inter-event $\delta = 0$, $\Delta \sigma_p = 0$), requiring **no fixed padding** and **zero future-event lookahead**.
- At inference time, as new clicks arrive ($20\% \to 40\% \to 60\% \to 80\%$), operators update incrementally in $\mathcal{O}(1)$ per event (for exponential decay and running counts/means).

### 2.5 Interpretability Mechanism
1. **Exact Human-Readable Decision Rules:** Every prediction follows a single root-to-leaf path, e.g., `IF cart_decay_300s > 0.85 AND same_prod(view -> cart) >= 1 AND dwell_accel < 0.72 THEN P(purchase) = 0.68`.
2. **Exact Polynomial-Time TreeSHAP (`[P33]`):** Local feature and global predicate attributions computed without approximation error.
3. **Calibration:** Leaf empirical probabilities are Platt/isotonic calibrated on the validation set to output reliable purchase probabilities.

### 2.6 Computational Complexity & Comparison
- **Sequence Feature / Predicate Materialization:** $\mathcal{O}(k)$ per prefix (or $\mathcal{O}(1)$ incremental streaming per incoming click).
- **Training:** $\mathcal{O}(|\Phi| \cdot N_{\text{train}} \log N_{\text{train}})$ — easily runs in seconds on CPU within 8 GB RAM for sampled/chunked Parquet training sets.
- **Inference:** $\mathcal{O}(\text{depth})$ (microseconds per sequence; fastest among all sequential models).

| Criterion | Standard DT | RF / XGB / LightGBM | GRU / LSTM / Transformer | **SeqDT (Proposed)** |
|---|---|---|---|---|
| Sequence order sensitivity | None (unless flattened) | Only via engineered lags | Native continuous hidden/attn state | Native transition motifs & time-decay operators |
| Single-path rule interpretability | High | Low (hundreds of trees) | None (black box) | **High** (single path + exact TreeSHAP) |
| CPU memory / latency (8 GB RAM) | Very low | Low | Moderate–High | **Very low** ($\mathcal{O}(\text{depth})$) |
| Risk / Limitation | Weak on complex sequential dependencies | Needs many trees; loses single-rule trace | Slower on CPU; opaque without perturbation XAI | Axis-aligned splits may underperform continuous neural encoders on subtle long-range patterns |
