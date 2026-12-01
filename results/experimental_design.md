# Stage 2: Experimental Design & Evaluation Protocol

**Project:** SeqVisionX — An Explainable Hybrid Platform for Intelligent Sequence Classification  
**Compute Envelope:** 8 GB RAM, 8 logical CPU cores, DuckDB + Parquet out-of-core preprocessing, PyTorch CPU / GBDT training.

---

## 1. Distinction Between Session-Level and Customer-Level Prediction

Clickstream studies frequently conflate session-level and user-level intent (`[P01]`, `[P12]`). SeqVisionX explicitly separates them:

1. **Primary Task — Session-Level Early Purchase Intention:**
   - **Unit of observation:** An inactivity-bounded browsing session $S = (x_1, \dots, x_L)$ (constructed by splitting raw `user_session` / `user_id` streams whenever consecutive inter-event gap $\Delta \tau > 30\text{ min}$, eliminating REES46's 60.7-day reused UUID artifact).
   - **Real-world setting:** Works identically for **anonymous/cold-start visitors** (zero prior customer history required), directly aligning with `[P06]`, `[P07]`, and Synerise cross-dataset transfer.
   - **Target $y_{\text{sess}} \in \{0, 1\}$:** $1$ if a `purchase` event occurs within the remainder of the session after prefix cutoff $t_k$ (and within $\Delta T = 24\text{h}$); $0$ otherwise.
2. **Secondary Task — Customer-Level Horizon Purchase Prediction:**
   - **Unit of observation:** A customer $u$'s chronological multi-session event trajectory up to a cutoff timestamp $t_c$.
   - **Target $y_{\text{cust}} \in \{0, 1\}$:** $1$ if customer $u$ executes a `purchase` within prediction horizon $\Delta T = 24\text{ hours}$ after $t_c$.
   - **Role in SeqVisionX:** Evaluated separately on multi-session customers (`3,058,927` customers in REES46) to test whether cross-session historical cues improve over session-only intent, without leaking future sessions into session-level baselines.

---

## 2. Early Prefix Construction (20%, 40%, 60%, 80%) & Prediction Horizon

### 2.1 Zero-Leakage Pre-Purchase Truncation
In REES46, a purchasing session may contain post-purchase views or multiple purchases. Simply taking the first $p\%$ of *all* events in a session would leak `purchase` events into 40%–80% prefixes. Therefore:
1. For positive sessions ($y=1$), identify the **first `purchase` event** at index $t_{\text{buy}}$ and define the **observable pre-purchase sequence** as $S_{\text{pre}} = S_{1 : t_{\text{buy}} - 1}$ (containing **only** `view`/`cart` events strictly before $t_{\text{buy}}$).
2. For negative sessions ($y=0$), verify that **no `purchase`** occurs anywhere in the session *and* no `purchase` occurs for that `user_id` within $\Delta T = 24\text{h}$ after session end, yielding $S_{\text{pre}} = S_{1:L}$.
3. Retain eligible sequences with $L_{\text{pre}} = |S_{\text{pre}}| \ge 5$ (Stage 1 verified **6,810,709** sessions in REES46 have $L \ge 5$ with a **12.11%** raw purchase rate). Shorter sessions ($L_{\text{pre}} \in \{2, 3, 4\}$) are evaluated in a separate short-session stress test, while $L=1$ sessions (35.9% of raw sessions) are documented as degenerate for multi-stage percentage prefixing.
4. For each completion ratio $p \in \{0.20, 0.40, 0.60, 0.80\}$, extract prefix length:
   $$k(p) = \max\!\left(1, \left\lfloor p \cdot L_{\text{pre}} \right\rfloor\right)$$
   At $L_{\text{pre}} \ge 5$, $k(0.20) \ge 1$, $k(0.40) \ge 2$, $k(0.60) \ge 3$, and $k(0.80) \ge 4$.
5. **Prediction Horizon:** From cutoff time $t_{k(p)}$, positive labels satisfy $0 < t_{\text{buy}} - t_{k(p)} \le 24\text{ hours}$ within the active session.

---

## 3. Leakage-Free Temporal & Customer-Disjoint Data Splitting

Guided by Ji et al. (`[P18]`) and Stage 1 findings (`1,401,758` shared users across Oct–Nov, plus the `2019-11-15` zero-purchase logging outage):

| Split | Date Window (UTC) | Purpose | Anomaly & Leakage Controls |
|---|---|---|---|
| **Train** | `2019-10-01` to `2019-10-24` | Model fitting & scaler/vocab estimation | Deduplicated; extreme bot accounts capped (`>200` sessions/month); 30-min re-sessionized |
| **Validation** | `2019-10-25` to `2019-10-31` | Hyperparameter tuning, threshold calibration, early stopping | **Customer-disjoint** from Train (`user_id` $\notin \mathcal{U}_{\text{train}}$) |
| **Test (Clean)** | `2019-11-01` to `2019-11-13` & `2019-11-18` to `2019-11-30` | Primary unbiased generalization evaluation | **Customer-disjoint** from Train & Val (`user_id` $\notin \mathcal{U}_{\text{train}} \cup \mathcal{U}_{\text{val}}$); excludes Nov 14–17 logging anomaly |
| **Test (Anomaly Sensitivity)** | `2019-11-14` to `2019-11-17` | Stress-test on traffic surge / logging anomaly | Evaluated separately; never mixed into clean headline metrics |

- **Scalability & Deterministic Sampling (8 GB RAM):** Out-of-core DuckDB builds the full cleaned session Parquet store first; stratified/temporal reservoir sampling with fixed seed `42` extracts reproducible CPU-tractable splits (e.g., 400K–600K sessions across splits -> 1.6M–2.4M prefix samples) while preserving the true class imbalance ratio rather than artificially balancing Test/Val sets!
- **Feature & Encoder Isolation:** Category/brand frequency encodings, target-free summary statistics, and numerical scalers (`StandardScaler`/`RobustScaler`) are fit **exclusively on the Train split** (fixing ECTS normalization leakage identified in `[P25]`).

---

## 4. Model Comparison Suite & Class Imbalance Strategy

1. **Baselines (Stage 4):** Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM.
2. **Sequence Models (Stage 5):** GRU, LSTM, Causal Transformer Encoder.
3. **Proposed Models (Stage 6):** `SeqDT` and `EASP-Net`.
4. **Imbalance Handling:** Because purchase rates are ~6.1% overall (~12.1% for $L \ge 5$), we use **cost-sensitive class weighting** (`class_weight='balanced'` / `scale_pos_weight = N_neg / N_pos`), **Focal Loss** ($\gamma \in \{0, 1, 2\}$) for neural models, and **Validation PR-curve threshold tuning** for F1. We explicitly **avoid SMOTE** on sequential/categorical data, as synthetic interpolation distorts discrete event transitions.

---

## 5. Evaluation Metrics, Ablations, Significance & Robustness

- **Primary Metrics (Imbalance-Prioritized):** **PR-AUC (Average Precision)** and **F1-Score** (at Val-calibrated threshold).
- **Secondary Metrics:** Precision, Recall, ROC-AUC, Accuracy, Brier Score / ECE (probability calibration), Confusion Matrix, Training Time (s), Inference Latency (ms / 1,000 prefixes on CPU).
- **Granularity:** Reported **overall** and **separately at 20%, 40%, 60%, and 80%** sequence completion.
- **Statistical Significance Testing:**
  - Multi-seed runs (`seeds = {42, 123, 2025}`) for neural/stochastic models.
  - **Stratified Bootstrap (1,000 resamples)** for 95% confidence intervals on PR-AUC and ROC-AUC.
  - **Paired McNemar's test** on test-set classification errors and **paired Wilcoxon / bootstrap difference test** on PR-AUC between `EASP-Net`/`SeqDT` and top baselines (LightGBM, XGBoost, GRU, Transformer).
- **Ablation Studies:** Component removal on EASP-Net (no sequence branch, no tabular branch, concatenation vs prefix-aware gate, linear vs tree head, GRU vs Transformer, Focal vs BCE) and SeqDT (static DT vs sequence-predicate SeqDT vs LightGBM on identical predicate space).
- **Robustness Checks:** (1) Missing `category_code`/`brand` dropout stress test, (2) short ($L \in [2,4]$) vs long ($L > 20$) sessions, (3) clean Nov vs Nov 14–17 anomaly window, (4) returning-customer vs strict cold-start cohort.
- **Cross-Dataset Validation (Stage 9):** Evaluate trained/adapted pipeline on secondary dataset (Synerise RecSys 2025 once provided, or public fallback dataset selected in `dataset_research.md`).
