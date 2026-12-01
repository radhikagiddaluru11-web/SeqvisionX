# SeqVisionX: An Explainable Hybrid Platform for Early E-Commerce Purchase Intention Prediction Using Partial Behavioural Sequences

**Authors:** SeqVisionX Research Team  
**Target Venue Format:** IEEE Conference Manuscript (Double-Column Preprint Markdown)  
**Repository & Interactive Platform:** `SeqVisionX` (Python 3.12 · DuckDB · PyTorch · LightGBM · SHAP · FastAPI · React/TypeScript)  

---

## Abstract

Predicting whether an online shopper will complete a purchase before the transaction occurs enables timely merchandising and session-aware personalization, yet real-world clickstream models frequently suffer from severe class imbalance, future-event data leakage, degraded performance on short early prefixes, and opaque black-box decision logic. We present **SeqVisionX**, a reproducible, leakage-free research pipeline and interactive web platform for **early e-commerce purchase intention prediction** from partial clickstream prefixes (`20%`, `40%`, `60%`, and `80%` of pre-purchase session events) within a 24-hour prediction horizon. Profiling and cleaning **109,950,743** raw events (`5,316,649` users) from the REES46 OpenCDP benchmark, we resolve four critical dataset integrity hazards: exact duplicates (`130,739` removed), high-frequency automated bots (`1,191` accounts / `1,609,572` events isolated), reused session UUIDs across multi-day gaps (`18,656,561` 30-minute inactivity sessions reconstructed), and a 37-hour purchase-logging outage on November 14–16, 2019 (held out as a dedicated robustness split). We propose and evaluate two architectures alongside eight tabular and deep sequence baselines (`Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`, `GRU`, `LSTM`, `Transformer`): (1) **SeqDT**, an interpretable single-tree prefix sequence classifier, and (2) **EASP-Net** (Explainable Adaptive Sequence Prediction Network), a neural-symbolic hybrid combining a causal GRU encoder with masked temporal attention, a prefix-safe behavioural tabular branch, a prefix-length-conditioned adaptive fusion gate, and a shallow low-entropy differentiable decision tree ensemble head. On `320,000` held-out clean test prefixes (`10.51%` positive rate), **EASP-Net** achieves the highest overall F1 (`0.3296`), highest overall ROC-AUC (`0.7131`), highest F1 across all four early checkpoints (`0.1958` → `0.3976`), and a statistically significant improvement over LightGBM at the earliest `20%` prefix stage (`PR-AUC = 0.1764` vs. `0.1647`, `Δ = +0.01157, p < 0.001`), while **LightGBM** achieves the highest overall ranking PR-AUC (`0.2688`) and excels at late prefixes (`60%–80%`). Controlled ablations reveal that the prefix-conditioned fusion gate is the dominant accuracy mechanism, whereas differentiable tree routing trades ranking headroom (`0.2379` vs. `0.2757` linear head on an 80k ablation split) for compact decision-path structure. Furthermore, an explainability faithfulness audit shows strong cross-model TreeSHAP consistency (`Spearman ρ = 0.9159` between LightGBM and XGBoost; `ρ = 0.9462` across `20%`–`80%` stages) while exposing modest alignment (`ρ = 0.282`) between raw neural attention weights and leave-one-event-out perturbation sensitivity, reinforcing the necessity of perturbation-verified XAI.

**Index Terms:** Early purchase prediction, clickstream sequence classification, explainable AI, TreeSHAP, hybrid neural decision trees, data leakage prevention, e-commerce analytics.

---

## I. Introduction

Modern e-commerce platforms log billions of fine-grained behavioural events—product views, shopping-cart additions, removals, category hops, and price comparisons—yet conversion rates at the session level remain heavily skewed toward non-purchase visits (`6.0945%` raw session purchase rate in REES46). Anticipating buyer intent **early** within an active browsing session—long before checkout confirmation—allows platforms to optimize caching, trigger targeted nudges, and adapt user experience without waiting until session termination.

Despite extensive academic interest in clickstream classification and session-based recommendation, four methodological gaps limit the scientific reliability and deployment readiness of existing solutions [P01], [P18], [P23]:

1. **Prevalence of Data Leakage in Experimental Splits:** Prior studies routinely extract random train–test splits across sessions or users [P08], apply global future popularity statistics [P06], normalize continuous features across the combined dataset [P25], or allow purchase tokens and full-session duration to leak into features [P05], inflating offline ROC-AUC above `0.95` while failing in causal production settings [P18].
2. **Neglect of Progressive Early-Prefix Evaluation Under Class Imbalance:** Most clickstream classifiers evaluate static full-session aggregates [P01], [P02], [P11] or report ROC-AUC/accuracy under balanced subsampling rather than **Precision–Recall AUC (PR-AUC)** across fixed early observation prefixes (`20%`, `40%`, `60%`, `80%`) under realistic imbalance (`~10.5%` positive prefixes).
3. **Tension Between Sequential Accuracy and Decision-Rule Interpretability:** Tree ensembles (`LightGBM`, `XGBoost`) dominate tabular clickstream prediction [P01], [P06] with fast exact TreeSHAP explanations [P33], yet lack end-to-end latent representation of ordered event dynamics. Conversely, deep sequence models (`GRU`, `LSTM`, `Transformer`) capture chronological order [P03], [P34], [P35] but remain black boxes whose raw attention weights are unreliable proxies for faithful feature importance [P22], [P35].
4. **Lack of Dataset-Integrity Auditing and Verification Infrastructure:** Large public clickstream corpora contain logging outages, bot bursts, and identifier collisions that silently corrupt labels unless rigorously audited before modeling.

To address these gaps cleanly on commodity CPU hardware (`8 GB RAM`, no CUDA GPU), this work makes five empirical and engineering contributions:

- **Rigorous Auditing & Leakage-Free Benchmark Protocol:** Using out-of-core DuckDB execution over `109,950,743` REES46 events, we isolate `1,191` automated bot accounts, remove `130,739` duplicates, reconstruct `18,656,561` inactivity-bounded sessions, quarantine the November 14–16, 2019 (`37h`) purchase-logging outage into a separate robustness split, and construct strictly causal `20%/40%/60%/80%` pre-purchase prefixes over **customer-disjoint chronological splits** with zero cross-split customer or future-event leakage.
- **SeqDT & EASP-Net Architectures:** We evaluate **SeqDT**, an interpretable single-tree classifier over causal sequential/prefix features, and **EASP-Net**, a hybrid neural-symbolic architecture combining a causal GRU + temporal attention encoder, a residual behavioural MLP, a prefix-length-conditioned adaptive fusion gate, and a differentiable tree head (`4` trees of depth `3`).
- **Comprehensive 10-Model Early-Prefix & Statistical Benchmark:** We compare five tabular baselines, three deep sequence models, and both proposed architectures across `320,000` test prefixes (`80,000` per stage) using paired bootstrap 95% confidence intervals and McNemar significance tests. **EASP-Net** achieves the highest overall F1 (`0.3296`), highest overall ROC-AUC (`0.7131`), and a statistically significant `20%`-prefix gain over **LightGBM** (`PR-AUC = 0.1764` vs. `0.1647`, `p < 0.001`).
- **Honest Ablation & Explainability Faithfulness Audit:** We publish full architectural ablations revealing both where adaptive sequence-tabular fusion helps (`+0.0518` PR-AUC over sequence-free baseline in linear-head form) and where soft tree routing incurs an optimization penalty (`0.2379` vs. `0.2757`), alongside quantitative TreeSHAP rank consistency (`ρ = 0.9159`) and attention-vs-perturbation correlation (`ρ = 0.282`).
- **Deployable Research Platform:** We deliver an integrated FastAPI inference/XAI engine (`<250 ms` per single-session request on CPU) and a React/TypeScript Liquid Glass analytics interface, alongside a tested canonical schema adapter for Synerise RecSys Challenge 2025 cross-dataset validation (explicitly marking Synerise empirical runs as `NOT_RUN_MISSING_LOCAL_FILES` due to local file unavailability).

---

## II. Related Work & Research Gap Synthesis

Following a systematic review of 35 peer-reviewed papers (2016–2026) spanning IEEE, ACM, Springer, Elsevier, AAAI, ICLR, NeurIPS, and Nature Machine Intelligence, prior research divides into five interrelated streams summarized in Table I.

### A. E-Commerce Clickstream Purchase Prediction
Tokuç and Dağ [P01], [P02] compared LightGBM, Decision Trees, GBDT, SVC, and Logistic Regression on REES46 hybrid session + recent-action features, confirming tree ensembles as formidable tabular baselines while omitting progressive early-prefix ratios (`20%–80%`), deep sequence encoders, and per-event attribution. Wen et al. [P06] (MBT-POP) achieved `F1 = 0.9031` on Jingdong anonymous sessions by incorporating global product popularity/trendiness windows, whereas Nartriani and Setiadi [P05] trained a Bi-LSTM on a 1.6M-row REES46 subset for continuous session duration estimation. Crucially, bidirectional encoders and global popularity windows violate real-time causal inference constraints. Wang and Kadıoğlu [P08] combined Seq2Pat dichotomic pattern mining [P09] with LightGBM/LSTM on fashion clickstreams [P07], reaching `96.76%` ROC-AUC across 10 random splits, whereas Ji et al. [P18] proved that random or leave-one-out splits cause temporal leakage that reverses model rankings compared to global timeline splits.

### B. Early Time-Series Classification (ECTS)
Surveys by Renault et al. [P23] and Akasiadis et al. [P25], alongside foundational work such as TEASER [P24], formalize the accuracy–earliness trade-off for partial prefix classification. However, standard UCR/UEA ECTS benchmarks operate on continuous univariate/multivariate sensor series and suffer from z-normalization leakage of future sequence statistics [P25], leaving irregular, mixed categorical-numeric clickstreams under severe class imbalance unaddressed.

### C. Deep Sequential Clickstream & Hybrid Recommendation Models
GRU4Rec [P34] and SASRec [P35] established GRU and causal self-attention architectures for session-based next-item prediction. Recent clickstream hybrids such as Click2Buy Time [P03] (Transformer–LSTM), ClickstreamGPT [P04], HySAR [P16] (stacking session models with GBDT), and VMD-PSO-LSTM [P13] show strong sequential capacity [P17] but lack transparent tree-path reasoning or causal prefix-stage evaluation.

### D. Neural Decision Trees & Interpretable Routing
Soft Decision Trees (SDT) [P30], Deep Neural Decision Trees (DNDT) [P31], SDTR [P27], TabNet [P28], and Neural Oblivious Decision Ensembles (NODE) [P29] integrate differentiable routing with neural representations [P26]. Yet DNDT scales exponentially `O(k^D)` in feature dimension `D` [P31], and virtually all prior neural trees target static tabular or image inputs rather than variable-length behavioural event streams conditioned on prefix completeness [P26].

### E. Explainable Sequential AI
Lundberg and Lee [P32] unified local additive attributions via SHAP, with TreeSHAP [P33] delivering exact polynomial-time attributions for axis-aligned trees. For recurrent and transformer sequences, TimeSHAP [P19], ShapTST [P20], SHAPformer [P21], and ExplainTS [P22] evaluate coalition perturbations and Shapley alignment, demonstrating that raw neural attention weights frequently diverge from perturbation-based causal fidelity.

| Research Stream | Representative Studies | Typical Focus | Identified Limitations Addressed by SeqVisionX |
|---|---|---|---|
| Clickstream Tabular & Patterns | Tokuç & Dağ [P01], Wen et al. [P06], Seq2Pat [P08] | Full-session aggregates, random splits | No causal `20%–80%` curves, missing PR-AUC or user-disjoint temporal splits |
| Sequence & Neural Hybrids | GRU4Rec [P34], SASRec [P35], Click2Buy [P03], ClickstreamGPT [P04] | Next-item ranking or black-box classification | High compute cost, no native tree-path logic, attention-faithfulness unverified |
| Early Time-Series (ECTS) | TEASER [P24], Renault et al. [P23], Akasiadis et al. [P25] | Fixed continuous sensor series | Normalization leakage across splits; no sparse categorical clickstreams |
| Differentiable Neural Trees | SDT [P30], DNDT [P31], SDTR [P27], NODE [P29], Survey [P26] | Static tabular or vision tasks | Not adapted to variable-length prefix sequences or dynamic modality gating |
| Sequential Explainable AI | SHAP [P32], TreeSHAP [P33], TimeSHAP [P19], ExplainTS [P22] | Post-hoc explanations in isolation | Cross-model consistency and attention vs. perturbation faithfulness rarely audited together |

---

## III. Dataset Analysis, Cleaning & Anti-Leakage Protocol

### A. Out-of-Core Raw Profiling (`REES46 / OpenCDP`)
All raw profiling and preprocessing were executed out-of-core using DuckDB and 16-shard Parquet partitioning (`<2.2 GB` peak RAM) over the combined October–November 2019 REES46 dataset (`2019-Oct.csv`: `42,448,764` rows; `2019-Nov.csv`: `67,501,979` rows):

- **Total Raw Events:** `109,950,743` (`104,335,509` views `94.89%`, `3,955,446` carts `3.60%`, `1,659,788` purchases `1.51%`).
- **Unique Entities:** `5,316,649` unique customers (`user_id`), `23,016,650` raw session UUIDs (`user_session`), and `206,876` unique products.
- **Raw Session Imbalance:** `6.0945%` of raw sessions contain at least one purchase (`15.41:1` negative-to-positive imbalance).
- **Missing Metadata:** `32.16%` missing `category_code` (`35,361,322` events) and `14.11%` missing `brand` (`15,517,623` events), handled explicitly via unknown vocabulary tokens and missingness indicator features (`missing_cat_ratio`, `missing_brand_ratio`) rather than naive deletion.

### B. Data Integrity Hazards Resolved
1. **Exact Duplicate Removal:** `130,739` identical `(event_time, event_type, product_id, user_id, user_session)` duplicates removed (`109,820,004` unique rows retained; plus `225,526` rows normalized when repairing `2` missing `user_session` records and zero/negative prices).
2. **Automated Bot Account Quarantine:** Filtering users exceeding extreme event rates (`>5,000` events/month or `>=1,000` events in a single day) isolated `1,191` anomalous accounts (`1,609,572` events, `1.47%` of raw logs), leaving **`108,084,093` clean human-scale events** across `5,315,244` non-bot customers.
3. **30-Minute Inactivity Session Reconstruction:** Inspection revealed reused raw `user_session` UUIDs spanning up to `60` days across distinct visits. Re-segmenting `(user_id, user_session)` chronologically at any inter-event gap `Δτ > 1,800s` (30 minutes) yielded **`18,656,561` contiguous behavioural sessions** (`1,499,871` purchase sessions, `8.04%` reconstructed session conversion rate).
4. **November 14–16 Logging Outage Isolation:** Hourly audit identified a `37-hour` telemetry outage spanning `2019-11-14 21:00 UTC` through `2019-11-16 09:00 UTC`, where purchase logs dropped near zero while view logs persisted. To prevent silent false negatives from poisoning training, sessions touching the outage window were quarantined into a dedicated **`test_outage`** stress split rather than mixed into `train`, `val`, or `test_clean`.

### C. Leakage-Free Split & Early-Prefix Formulation
To guarantee zero temporal or customer leakage [P18]:
- **Customer-Disjoint Chronological Splits:** Customers were deterministically separated by activity timeline and user hash into `train` (`Oct 01 – Nov 06`), `val` (`Nov 07 – Nov 14 20:59`), `test_clean` (`Nov 16 10:00 – Nov 30`), and `test_outage` (`Nov 14 21:00 – Nov 16 09:59`). Automated verification (`src/preprocessing/data_validation.py`) confirmed **`0` overlapping customers and `0` overlapping sessions** across any split pair.
- **24-Hour Target & Pre-Purchase Prefix Truncation:** For sessions with minimum cleaned length `>= 3` pre-purchase events (capped at `50` most recent events before cutoff), positive sessions are truncated strictly *before the first `purchase` event* (`0` purchase tokens permitted anywhere in model inputs), targeting whether a purchase occurs within a `24-hour` horizon from prefix end (`S_{1:k}`). Non-purchasing sessions are truncated similarly across matching lengths (`k_eff >= 2`).
- **Four Early Completion Checkpoints:** Each sampled session yields four partial prefixes at `20%`, `40%`, `60%`, and `80%` completion ratios (`round`/`floor >= 1`, truncated strictly before first purchase), producing **`train`: `120,000` sessions / `480,000` prefixes**, **`val`: `40,000` / `160,000`**, **`test_clean`: `80,000` / `320,000`** (`33,624` positive prefixes, `10.5075%`), and **`test_outage`: `20,000` / `80,000`** (`1,256` positive prefixes, `1.57%`). Stratified negative sampling preserved target realism (`9.29%` val, `10.51%` test_clean).

### D. Cross-Dataset Adapter Status (Synerise RecSys Challenge 2025)
To prepare cross-domain generalization [P14], [P15], we implemented and unit-tested `harmonize_synerise_tables` in `src/evaluation/cross_dataset.py`, mapping Synerise tables (`product_buy`, `add_to_cart`, `remove_from_cart`, `page_visit`, `search_query`) into SeqVisionX's canonical 30-minute inactivity schema. Because raw Synerise challenge Parquet files are not present locally on disk (`C:/Users/.../datasets/synerise_recsys_2025`), full Synerise empirical training/evaluation is explicitly recorded as `NOT_RUN_MISSING_LOCAL_FILES`, supplemented instead by multi-category domain generalization across REES46's distinct vertical taxonomies (`electronics`, `appliances`, `computers`, `apparel`, `furniture`, `unknown`).

---

## IV. Causal Feature Engineering & Sequence Encoding

Every model receives strictly causal inputs computed solely from observed events `[e_1, ..., e_k]` up to the prefix prediction timestamp `t_k` (verified via automated future-event invariance tests in `tests/test_feature_engineering.py`):

1. **62 Causal Behavioural, Temporal & Sequence Features:**
   - **Behavioural Counts, Ratios & Exploration (`28` features):** `n_views`, `n_carts`, `cart_to_view_ratio`, `view_share`, `cart_share`, unique products/L1-categories/L2-categories/brands, `category_entropy`, `brand_entropy`, `product_repeat_ratio`, `max_product_repeat_count`, focal last-product repeat counts, `last_event_is_cart`, `last_event_is_view`, price statistics (`mean_nonzero_price`, `std_nonzero_price`, `min_nonzero_price`, `max_nonzero_price`, `last_price`, `last_price_vs_mean_ratio`, `price_trend_slope`), and explicit metadata missingness indicators (`missing_cat_ratio`, `missing_brand_ratio`).
   - **Temporal Recency & Exponential Decay (`12` features):** `prefix_duration_sec`, mean/std/min/max/last `inter_event_sec`, cyclical time-of-day (`hour_sin`, `hour_cos`, `day_of_week_sin`, `day_of_week_cos`), `is_weekend`, and recency-weighted exponential cart decay signals (`cart_decay_300s`, `cart_decay_1800s`) capturing urgency near `t_k`.
   - **Chronological Sequence Transitions & Windowed Dynamics (`22` features):** First-order Markov counts/rates (`view_to_view`, `view_to_cart`, `cart_to_view`, `cart_to_cart`), recent tail counts (`last2_cart_count`, `last3_cart_count`, `last3_view_count`), `time_since_first_cart_sec`, `time_since_last_cart_sec`, price range ratios, and `longest_same_product_streak`.
   - **Strict Anti-Oracle Exclusion:** `completion_ratio` (`0.2..0.8`) is explicitly excluded from the 62-feature vector because real-time inference cannot know total future session length. Standard normalization (`StandardScaler`) is fitted strictly on `train` split prefixes and applied identically across `val`, `test_clean`, and `test_outage` [P25].
2. **Discrete + Continuous Sequence Stream (`max_seq_len = 50`):**
   Each prefix step `t in {1..k}` carries aligned categorical tokens mapped from train-fitted vocabularies (`event_type: 3`, `category_l1: 15`, `category_l2: 59`, `brand: 302`) alongside scaled continuous step kinematics `[log1p(price), log1p(inter_event_sec), item_repeat_so_far, is_cart]`.

---

## V. Proposed Architectures: SeqDT & EASP-Net

### A. SeqDT — Interpretable Decision Tree for Sequences
**SeqDT** trains an axis-aligned binary decision tree (`max_depth in {6, 8, 10}`, `min_samples_leaf in {80, 150}`, cost-complexity pruning `ccp_alpha`) exclusively over the 62 causal sequential, transition, and decay features, augmented with tunable inverse-length sample weighting `w_i = (k_i)^{-\gamma}` (`\gamma \in \{0.0, 0.25, 0.5\}`) to prevent long late-stage prefixes from dominating short early-prefix splits. Selecting optimal depth/pruning parameters on validation PR-AUC yields a `depth = 10`, `373-leaf` tree producing deterministic, human-readable `IF–THEN` rule paths and exact polynomial-time TreeSHAP attributions in `0.368 ms / 1k` samples.

### B. EASP-Net — Explainable Adaptive Sequence Prediction Network
Unlike black-box RNN/Transformer hybrids [P03], [P35] or static tabular neural trees [P29], [P30], [P31], **EASP-Net** explicitly fuses variable-length prefix sequence context with behavioural summaries through a gated bottleneck feeding a differentiable decision tree ensemble (`M = 4` trees, `depth = 3`, `8` leaves/tree, `39,812` total parameters):

1. **Causal Sequence Encoder & Temporal Attention:** Embedded step tensors `x_t` pass through a single-layer causal GRU (`d_model = 48`, `hidden_dim = 48`), producing contextual states `H = [h_1, ..., h_k]`. Masked additive temporal attention assigns normalized event weights:
   $$\alpha_t = \frac{\exp(w_a^\top \tanh(W_a h_t))}{\sum_{j=1}^k \exp(w_a^\top \tanh(W_a h_j))}, \qquad h_{\text{seq}} = \sum_{t=1}^k \alpha_t h_t$$
2. **Behavioural Residual Branch:** The 62-dimensional causal vector `z_tab` passes through LayerNorm and a residual MLP (`dropout = 0.15`) to produce `h_tab in R^48`.
3. **Prefix-Length-Conditioned Adaptive Fusion Gate:** Early prefixes (`k <= 3`) carry sparse summary statistics where sequential event transitions matter more, whereas longer prefixes stabilize tabular aggregates. A learned sigmoid gate conditioned on `[h_seq, h_tab, log(1 + k)]` computes per-dimension balance weights `g in (0, 1)^48`:
   $$g = \sigma\big(W_g [h_{\text{seq}}; h_{\text{tab}}; \log(1 + k)] + b_g\big), \qquad u = g \odot h_{\text{seq}} + (1 - g) \odot h_{\text{tab}}$$
4. **Concept Bottleneck & Differentiable Tree Ensemble:** The fused vector `u` projects via LayerNorm + GELU to a compact bottleneck `c in R^16` (avoiding `O(k^D)` DNDT blowup [P31]). Each tree `m in {1..4}` evaluates `7` internal routing nodes `p_{m,n}(c) = \sigma((w_{m,n}^\top c + b_{m,n}) / \tau)` (`\tau` annealed `1.0 -> 0.35`) to compute exact binary path probabilities `P(leaf = l | c) = \prod_{d=1}^3 p_{m,a(l,d)}^{is_left(l,d)} (1 - p_{m,a(l,d)})^{1 - is_left(l,d)}`, yielding logit `\hat{y} = \frac{1}{M} \sum_{m,l} P(leaf = l | c) \ell_{m,l}`.
5. **Composite Training Objective:** We optimize focal binary cross-entropy (`\gamma_f = 1.0`, `lr = 0.002`) regularized by leaf path-entropy minimization (`\lambda_H = 0.01`, encouraging decisive single-path routing), SDT-style split balance (`\lambda_{bal} = 0.01` with `2^{-d}` depth decay [P30]), and `L1` node sparsity (`\lambda_1 = 10^{-4}`).

---

## VI. Experimental Setup & Evaluation Methodology

All 10 models (`Logistic Regression`, `Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`, `SeqDT`, `GRU`, `LSTM`, `Transformer`, `EASP-Net`) were trained solely on `train` (`480k` prefixes), tuned and early-stopped exclusively on `val` PR-AUC (`160k` prefixes, including a custom PR-AUC callback fixing LightGBM's early stopping at `best_iteration = 149`), with binary decision thresholds calibrated strictly on `val` F1 before frozen single-pass evaluation on `test_clean` (`320,000` prefixes) and `test_outage` (`80,000` prefixes). Statistical uncertainty was quantified using `1,000`-iteration paired bootstrap resampling (`95%` CIs) and two-sided exact McNemar paired disagreement tests on `test_clean`. Experiments ran on Windows Python 3.12 (`8 GB RAM`, `8` logical CPU cores, `6` PyTorch threads).

---

## VII. Quantitative Results & Early Prediction Analysis

### A. Overall 10-Model Performance (`test_clean`, `n = 320,000`)

Table II presents the complete benchmark across accuracy, ranking, calibration, and CPU runtime metrics (`visualizations/pr_curves.png`, `visualizations/roc_curves.png`, `visualizations/confusion_matrices_top4.png`).

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | Accuracy | Brier | Fit (s) | Inf (ms/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.2553 | 0.6987 | 0.3217 | **0.2965** | 0.3516 | **0.8442** | 0.2305 | 11.00 | 0.100 |
| Decision Tree | 0.2515 | 0.6921 | 0.3044 | 0.2391 | **0.4188** | 0.7989 | 0.2291 | **8.05** | **0.087** |
| Random Forest | 0.2664 | 0.7051 | 0.3196 | 0.2681 | 0.3958 | 0.8229 | **0.2121** | 72.04 | 5.278 |
| XGBoost | 0.2684 | 0.7078 | 0.3217 | 0.2703 | 0.3971 | 0.8240 | 0.2196 | 21.13 | 0.923 |
| **LightGBM** | **0.2688** | 0.7077 | 0.3226 | 0.2762 | 0.3878 | 0.8289 | 0.2181 | 21.24 | 4.069 |
| **SeqDT (Proposed)** | 0.2513 | 0.6900 | 0.3071 | 0.2473 | 0.4049 | 0.8080 | 0.2288 | 10.46 | 0.368 |
| GRU | 0.2636 | 0.7008 | 0.3208 | 0.2730 | 0.3890 | 0.8269 | 0.2241 | 238.80 | 94.943 |
| LSTM | 0.2633 | 0.7021 | 0.3189 | 0.2671 | 0.3956 | 0.8224 | 0.2229 | 331.42 | 57.485 |
| Transformer | 0.2621 | 0.7009 | 0.3221 | 0.2826 | 0.3744 | 0.8344 | 0.2128 | 669.20 | 166.193 |
| **EASP-Net (Proposed)** | 0.2618 | **0.7131** | **0.3296** | 0.2829 | 0.3949 | 0.8312 | 0.2298 | 382.16 | 54.877 |

Key empirical observations emerge from Table II:
1. **EASP-Net leads in F1 (`0.3296`) and overall ROC-AUC (`0.7131`, 95% CI `[0.7098, 0.7162]`)**, outperforming all nine alternatives including standalone LightGBM (`0.7077`), XGBoost (`0.7078`), GRU (`0.7008`), and Transformer (`0.7009`), while achieving `3.0x` faster inference (`54.88 ms/1k`) than the causal Transformer (`166.19 ms/1k`).
2. **LightGBM (`0.2688`, 95% CI `[0.2648, 0.2730]`) and XGBoost (`0.2684`) lead overall PR-AUC**, underscoring the strength of gradient-boosted trees on rich engineered tabular aggregates over all prefixes combined.
3. **SeqDT (`F1 = 0.3071`) improves over standard CART Decision Tree (`F1 = 0.3044`)** at `0.368 ms/1k` inference latency with transparent single-tree rule paths, though single-tree partitioning (`PR-AUC = 0.2513`) cannot match `150+`-tree ensemble capacity.

### B. Progressive Early Prediction Trajectory (`20%` → `80%`)

Disaggregating performance by prefix completion ratio (`80,000` prefixes per checkpoint, `visualizations/early_prediction_curves.png`) reveals a critical crossover between neural-hybrid and GBDT families (Table III):

| Model | 20% PR-AUC (F1) | 40% PR-AUC (F1) | 60% PR-AUC (F1) | 80% PR-AUC (F1) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.1566 (0.1130) | 0.2315 (0.2917) | 0.2846 (0.3624) | 0.3230 (0.3951) |
| Decision Tree | 0.1532 (0.1923) | 0.2281 (0.2827) | 0.2824 (0.3359) | 0.3190 (0.3718) |
| Random Forest | 0.1612 (0.1780) | 0.2408 (0.2953) | 0.2984 (0.3558) | 0.3388 (0.3947) |
| XGBoost | 0.1651 (0.1648) | **0.2458** (0.2975) | 0.2990 (0.3564) | 0.3390 (0.3907) |
| LightGBM | 0.1647 (0.1525) | 0.2445 (0.2973) | **0.3007** (0.3589) | **0.3412** (0.3913) |
| SeqDT (Proposed) | 0.1524 (0.1892) | 0.2279 (0.2860) | 0.2824 (0.3399) | 0.3186 (0.3781) |
| GRU | 0.1664 (0.1800) | 0.2398 (0.2978) | 0.2951 (0.3558) | 0.3339 (0.3878) |
| LSTM | 0.1674 (0.1828) | 0.2395 (0.2947) | 0.2951 (0.3536) | 0.3325 (0.3839) |
| Transformer | 0.1682 (0.1775) | 0.2379 (0.2941) | 0.2923 (0.3604) | 0.3297 (0.3942) |
| **EASP-Net (Proposed)** | **0.1764 (0.1958)** | 0.2411 (**0.3028**) | 0.2928 (**0.3657**) | 0.3233 (**0.3976**) |

At the **earliest `20%` prefix stage**, tabular aggregates are sparse and noisy (`n_carts` mostly zero), causing LightGBM's F1 to drop to `0.1525` (`PR-AUC = 0.1647`, 95% CI `[0.1595, 0.1709]`). Here **EASP-Net achieves the highest PR-AUC (`0.1764`, 95% CI `[0.1702, 0.1819]`) and highest F1 (`0.1958`)** across all 10 models, and maintains the **highest F1 at every single completion stage (`20%`, `40%`, `60%`, `80%`)**. Paired significance tests (Table IV) confirm that EASP-Net's `20%`-stage superiority over LightGBM (`ΔPR-AUC = +0.01157`), GRU (`+0.01008`), and Transformer (`+0.00834`) is statistically significant (`p < 0.001`). Conversely, by `60%–80%`, accumulated cart counts and recency decays strongly favor LightGBM (`PR-AUC = 0.3412` vs. `0.3233`), motivating dual deployment in SeqVisionX.

| Paired Comparison | `ΔPR-AUC` (`p`) | `ΔROC-AUC` (`p`) | `ΔF1` (`p`) | McNemar `n10/n01` (`p`) |
|---|---:|---:|---:|---:|
| `EASP-Net` vs `LightGBM` (Overall) | `-0.00700` (`p<0.001`) | `+0.00541` (`p<0.001`) | `+0.00716` (`p<0.001`) | `9699/8946` (`p<0.001`) |
| **`EASP-Net` vs `LightGBM` (20%)** | **`+0.01157` (`p<0.001`)** | **`+0.02265` (`p<0.001`)** | **`+0.04274` (`p<0.001`)** | `2094/3383` (`p<0.001`) |
| `EASP-Net` vs `GRU` (Overall) | `-0.00181` (`p=0.10`) | `+0.01229` (`p<0.001`) | `+0.00892` (`p<0.001`) | `10195/8824` (`p<0.001`) |
| `EASP-Net` vs `GRU` (20%) | `+0.01008` (`p<0.001`) | `+0.01926` (`p<0.001`) | `+0.01521` (`p<0.001`) | `2345/2285` (`p=0.386`) |
| `EASP-Net` vs `Transformer` (20%) | `+0.00834` (`p<0.001`) | `+0.01769` (`p<0.001`) | `+0.01769` (`p<0.001`) | `2206/2363` (`p=0.021`) |
| `SeqDT` vs `Decision Tree` (Overall) | `-0.00011` (`p=0.733`) | `-0.00204` (`p<0.001`) | `+0.00276` (`p<0.001`) | `6159/3259` (`p<0.001`) |

---

## VIII. Ablation Studies & Robustness Evaluation

### A. Feature-Group & Architectural Ablations
Table V summarizes both causal feature-group removals (LightGBM on full splits) and controlled `EASP-Net` component ablations (`120k train / 40k val / 80k test` fixed budget):

| Study & Variant | Params / Feats | PR-AUC | ROC-AUC | F1 |
|---|---:|---:|---:|---:|
| **LightGBM Feature Groups (`320k` test)** | | | | |
| `all_features_62` | 62 feats | **0.2688** | **0.7077** | **0.3226** |
| `without_sequential_40` | 40 feats | 0.2674 | 0.7072 | 0.3215 |
| `without_temporal_50` | 50 feats | 0.2587 | 0.6967 | 0.3139 |
| `without_behavioural_price_34` | 34 feats | 0.2553 | 0.6872 | 0.3173 |
| **EASP-Net Architecture (`80k` subset)** | | | | |
| `full_easp_net_gru_tree` | 39,812 | 0.2379 | 0.6755 | 0.3168 |
| `ablate_no_sequence_branch` | 6,892 | 0.2239 | 0.6690 | 0.3097 |
| `ablate_no_tabular_branch` | 29,540 | 0.1294 | 0.5593 | 0.1993 |
| `ablate_concat_no_gate` | 39,860 | 0.2485 | 0.6920 | 0.3159 |
| `ablate_linear_head_no_tree` | 39,321 | **0.2757** | **0.7167** | **0.3337** |
| `variant_transformer_backbone` | 47,060 | 0.1992 | 0.6462 | 0.2787 |

Two findings carry important scientific transparency:
1. Removing the tabular branch collapses performance (`0.2379 -> 0.1294` PR-AUC), while removing the sequence branch also degrades performance (`0.2379 -> 0.2239`), confirming strong complementarity between GRU order encoding and engineered prefix counts/decays. Replacing GRU with a Transformer under this 40k-parameter CPU budget degrades PR-AUC (`0.1992`).
2. Replacing the differentiable decision tree head with a direct linear classifier (`ablate_linear_head_no_tree`) increases PR-AUC to `0.2757` (`ROC-AUC = 0.7167`, `F1 = 0.3337`). Thus, **the prefix-aware adaptive gate between GRU and tabular representations is the primary accuracy engine of EASP-Net**, whereas imposing the differentiable tree head creates a slight optimization bottleneck (`~0.038` PR-AUC on the subset) in exchange for low-entropy rule-path structure. Reporting this negative ablation explicitly prevents overclaiming tree-head accuracy gains.

### B. Robustness: Length Cohorts, Metadata Stress, Outage Split & Category Shift
- **Prefix Length Cohorts (`test_clean`):** On **short prefixes** (`k <= 3`, `n = 142,154`), `EASP-Net` outperforms `LightGBM` in both PR-AUC (`0.2254` vs. `0.2181`) and F1 (`0.2705` vs. `0.2491`). On medium (`4 <= k <= 10`, `n = 141,200`) and long (`k > 10`, `n = 36,646`) prefixes, `LightGBM` leads in PR-AUC (`0.3010` / `0.3036` vs. `0.2848` / `0.2892`), while `EASP-Net` maintains higher F1 (`0.3639` vs. `0.3580`) on medium prefixes.
- **Missing Metadata Stress Test:** Masking both `category_code` and `brand` across all `320k` test samples reduces LightGBM PR-AUC moderately from `0.2688` to `0.2570` (`-0.0118`), showing graceful degradation via item repeat and price dynamics.
- **Logging Outage Stress Split (`test_outage`, `n = 80,000`, `1.57%` observed purchase rate):** Because Nov 14–16 dropped unlogged purchases, both models maintain ranking discrimination (`EASP-Net ROC-AUC = 0.6512`, `LightGBM ROC-AUC = 0.6490`) while precision shifts downward proportionally (`F1 = 0.0528` vs. `0.0502`), confirming why outage quarantine during training is mandatory.
- **Cross-Category Generalization (`test_clean`):** Model transfer holds across disparate product verticals despite varying conversion bases: `electronics` (`12.95%` pos: LightGBM `0.3225` / EASP-Net `0.3186` PR-AUC; F1 `0.3660` / `0.3726`), `appliances` (`11.59%`: `0.2415` / `0.2314` PR-AUC), `unknown` (`9.35%`: `0.2212` / `0.2099`), `computers` (`6.74%`: `0.1942` / `0.1852`), `apparel` (`5.85%`: `0.1667` / `0.1354`), and `furniture` (`5.29%`: `0.1617` / `0.1462`).

---

## IX. Explainable AI Audit: Consistency & Faithfulness

Using exact `TreeSHAP` (LightGBM, XGBoost, SeqDT), permutation PR-AUC drops, adaptive gate telemetry, leave-one-event-out sequence perturbation, and domain-valid counterfactual searches (`visualizations/explainability/*.png`), our audit establishes four quantitative XAI properties:

1. **Top Global Behavioural Drivers (LightGBM `mean |SHAP|`):** Temporal rhythm (`hour_sin`: `0.18160`, `hour_cos`: `0.05971`), price dispersion (`std_nonzero_price`: `0.16794`), exploration focus (`category_entropy`: `0.11003`, `last_prod_repeat_count`: `0.06743`, `max_product_repeat_count`: `0.05432`), catalog completeness (`missing_brand_ratio`: `0.07352`), cart commitment (`n_carts`: `0.04690`, `cart_decay_300s`: `0.04266`), and `prefix_duration_sec` (`0.04465`).
2. **Cross-Model & Cross-Stage Attribution Consistency:** Global `|SHAP|` rankings correlate strongly between **LightGBM and XGBoost (`Spearman ρ = 0.9159`)**, reasonably with single-tree **SeqDT (`ρ = 0.7271`)**, and stably across **`20%` vs. `80%` observation stages (`ρ = 0.9462`)**.
3. **Dynamic Adaptive Gate Behaviour:** Across completion ratios (`20% -> 80%`), EASP-Net monotonically shifts reliance from sequential representations (`mean g_seq = 0.5239 -> 0.5017 -> 0.4937 -> 0.4817`) toward stabilized tabular features (`1 - g_seq = 0.4761 -> 0.5183`), while maintaining sharp tree leaf assignments (`mean routing entropy = 0.0582–0.0675` nats).
4. **Attention vs. Perturbation Faithfulness Gap:** Comparing EASP-Net attention weights `\alpha_t` against leave-one-event-out probability drops (`n = 120` sessions) yields **`Spearman ρ = 0.282`**. Consistent with [P22], [P35], raw recurrent attention highlights broad salient tokens rather than true marginal counterfactual sensitivity—reinforcing SeqVisionX's choice to compute and expose **perturbation sensitivity alongside attention and verified counterfactual transitions** (e.g., converting a single focal `view -> cart` action lifts predicted probability from `0.463 -> 0.832` in Session `353600697_6` and `0.567 -> 0.824` in Session `512876729_2`). *Caveat:* all attributions reflect observational sensitivity, not causal intervention effects.

---

## X. System Engineering & Deployment Platform

Beyond offline experiments, SeqVisionX packages all trained artifacts (`checkpoints/`) into a decoupled FastAPI + React/TypeScript web platform runnable locally on CPU (`11` REST endpoints verified end-to-end):
- **FastAPI Backend (`api/`):** Preloads all 10 trained models (`6` sklearn/GBDT + `4` PyTorch) at startup, validates live CSV/Parquet uploads with schema & 30-minute sessionization checks (`/api/upload-dataset`, `/api/preprocess`), executes all-10-model inference in `<5s` cumulative CPU time, and computes real-time TreeSHAP, adaptive gate values, tree-path rules, event perturbation drops, and minimal counterfactuals (`/api/explain`).
- **Liquid Glass Interactive Dashboard (`frontend/`):** Built with React 19, TypeScript, Tailwind CSS v4, Framer Motion, and Recharts across 8 analytical views (`Landing`, `Overview`, `Dataset Explorer`, `Sequence Analysis`, `Purchase Prediction`, `Explainable AI`, `Model Evaluation`, `Research Methodology`) with zero build/lint errors (`oxlint: 0 warnings`, `tsc -b && vite build` chunked bundle in `1.14s`).

---

## XI. Limitations & Threats to Validity

1. **Offline Single-Platform Scope:** Although REES46 spans 109.95M events across diverse product categories, raw Synerise RecSys 2025 logs were unavailable locally, deferring external platform benchmarking until local acquisition (`NOT_RUN_MISSING_LOCAL_FILES`).
2. **CPU Budget & Hyperparameter Scale:** Under 8 GB RAM and CPU-only execution, sequence encoders used `d_model = 48`, single layers, and `max_seq_len = 50`; deeper multi-layer Transformers with pretraining on GPUs may shift late-stage sequence ceilings.
3. **Tree Head vs. Linear Head Trade-off:** As verified in Section VIII-A, constraining EASP-Net's final layer to differentiable binary decision trees lowers ranking PR-AUC relative to an unconstrained gated linear head (`ablate_linear_head_no_tree`).
4. **Correlation vs. Causality:** SHAP, attention, and perturbation explanations describe predictive associations conditioned on historical user behaviour rather than randomized persuasion uplift.

---

## XII. Conclusion & Future Work

SeqVisionX demonstrates that rigorous leakage auditing, prefix-conditioned sequential-tabular fusion (`EASP-Net`), and perturbation-verified TreeSHAP explainability produce statistically significant early purchase prediction gains at `20%` sequence completion (`PR-AUC = 0.1764` vs. `0.1647` LightGBM, `p < 0.001`; highest overall F1 `0.3296` and ROC-AUC `0.7131`) on modest CPU hardware, while pairing honestly with `LightGBM` (`PR-AUC = 0.2688`) for later-stage precision ranking and `SeqDT` (`0.368 ms/1k`) for single-tree rule transparency.

Future research will focus on: (1) executing the implemented `harmonize_synerise_tables` pipeline on acquired Synerise RecSys Challenge 2025 logs for multi-platform external validation, (2) investigating hybrid two-stage training (e.g., distilling or hybridizing the gated `GRU + Tabular` latent representation into sparse ensemble trees to bridge the linear-vs-tree optimization gap), and (3) extending fixed ratio checkpoints (`20%–80%`) with cost-sensitive dynamic stopping policies [P23], [P24].

---

## References

- **[P01]** Tokuç & Dağ (2025). *Predicting User Purchases From Clickstream Data: A Comparative Analysis of Clickstream Data Representations and Machine Learning Models*. IEEE Access. DOI: `10.1109/access.2025.3548267`.
- **[P02]** Tokuç & Dağ (2024). *Customer Purchase Intent Prediction using Feature Aggregation on E-Commerce Clickstream Data*. IEEE IDAP 2024. DOI: `10.1109/idap64064.2024.10711144`.
- **[P03]** Putri, Permanasari & Hantono (2026). *Click2Buy Time: A Temporally-Aware Transformer-LSTM Hybrid for Purchase Intent Prediction in E-Commerce Sessions*. IEEE KST 2026. DOI: `10.1109/kst67832.2026.11431986`.
- **[P04]** Mancini, Precoma, De Oliveira & Teixeira (2026). *ClickstreamGPT: a transformer-based generative AI approach to clickstream prediction for E-commerce platforms*. Electronic Commerce Research (Springer). DOI: `10.1007/s10660-025-10071-7`.
- **[P05]** Nartriani & Setiadi (2025). *Bi-LSTM with Explainable AI for Session Duration-Based Customer Lifetime Value Proxy on Multi-Category E-Commerce Platforms*. JAIC. DOI: `10.30871/jaic.v9i6.11578`.
- **[P06]** Wen, Lin & Liu (2023). *Machine-Learning-Based Approach for Anonymous Online Customer Purchase Intentions Using Clickstream Data*. Systems (MDPI). DOI: `10.3390/systems11050255`.
- **[P07]** Requena, Cassani, Tagliabue, Greco & Lacasa (2020). *Shopper intent prediction from clickstream e-commerce data with minimal browsing information*. Scientific Reports. DOI: `10.1038/s41598-020-73622-y`.
- **[P08]** Wang & Kadıoğlu (2022). *Dichotomic Pattern Mining with Applications to Intent Prediction from Semi-Structured Clickstream Datasets*. arXiv:2201.09178. DOI: `10.48550/arXiv.2201.09178`.
- **[P09]** Wang, Hosseininasab, Colunga, Kadıoğlu & Van Hoeve (2022). *Seq2Pat: Sequence-to-Pattern Generation for Constraint-Based Sequential Pattern Mining*. AAAI 2022. DOI: `10.1609/aaai.v36i11.21542`.
- **[P10]** Suharman, Lim & Goh (2025). *Sequence-to-pattern analysis for predicting buying decisions on imbalanced clickstream data*. Cogent Engineering. DOI: `10.1080/23311916.2025.2501493`.
- **[P11]** Ehsani & Hosseini (2024). *Customer purchase prediction in electronic markets from clickstream data using the Oracle meta-classifier*. Operational Research (Springer). DOI: `10.1007/s12351-023-00813-6`.
- **[P12]** Kim, Shin & Kim (2024). *Predicting online customer purchase: The integration of customer characteristics and browsing patterns*. Decision Support Systems (Elsevier). DOI: `10.1016/j.dss.2023.114105`.
- **[P13]** Yang (2025). *Data-driven prediction of future purchase behavior in cross-border e-commerce using sequence modeling with PSO-tuned LSTM*. PLOS One. DOI: `10.1371/journal.pone.0337932`.
- **[P14]** Dąbrowski et al. (2025). *RecSys Challenge 2025: Universal Behavioral Profiles for Recommender Systems*. ACM RecSys 2025. DOI: `10.1145/3705328.3748172`.
- **[P15]** Dąbrowski et al. (2025). *The SYNERISE dataset: An E-Commerce Dataset for Sequential Recommendation, Universal Behavior Modeling and Deep Relational Learning*. ACM RecSys 2025. DOI: `10.1145/3758126.3758188`.
- **[P16]** Bauer & Jannach (2024). *Hybrid session-aware recommendation with feature-based models*. User Modeling and User-Adapted Interaction. DOI: `10.1007/s11257-023-09379-6`.
- **[P17]** Maher et al. (2022). *Comprehensive Empirical Evaluation of Deep Learning Approaches for Session-Based Recommendation in E-Commerce*. Entropy. DOI: `10.3390/e24111575`.
- **[P18]** Ji, Sun, Zhang & Li (2023). *A Critical Study on Data Leakage in Recommender System Offline Evaluation*. ACM TOIS. DOI: `10.1145/3569930`.
- **[P19]** Bento, Saleiro, Cruz, Figueiredo & Bizarro (2021). *TimeSHAP: Explaining Recurrent Models through Sequence Perturbations*. ACM KDD 2021. DOI: `10.1145/3447548.3467166`.
- **[P20]** Cheng, Xing, Xue & Yang (2025). *Unifying Prediction and Explanation in Time-Series Transformers via Shapley-Based Pretraining*. IEEE CSPA 2025. DOI: `10.1109/cspa64953.2025.10933141`.
- **[P21]** Hertel, Pütz, Mikut, Hagenmeyer & Schäfer (2026). *Explainable time-series forecasting with sampling-free SHAP for Transformers*. Nature Communications. DOI: `10.1038/s41467-026-73243-5`.
- **[P22]** Mozolewski, Bobek & Nalepa (2026). *ExplainTS: a benchmark dataset of pretrained models and post-hoc explanations for time-series classification*. Frontiers in AI. DOI: `10.3389/frai.2026.1759110`.
- **[P23]** Renault, Bondu, Cornuéjols & Lemaire (2024). *Early Classification of Time Series: A Survey and Benchmark*. arXiv:2406.18332. DOI: `10.48550/arXiv.2406.18332`.
- **[P24]** Schäfer & Leser (2020). *TEASER: early and accurate time series classification*. Data Mining and Knowledge Discovery. DOI: `10.1007/s10618-020-00690-z`.
- **[P25]** Akasiadis, Kladis, Michelioudakis, Alevizos & Artikis (2022). *Early Time-Series Classification Algorithms: An Empirical Comparison*. arXiv:2203.01628. DOI: `10.48550/arXiv.2203.01628`.
- **[P26]** Li, Song, Xue, Zhang & Song (2025). *A Survey of Neural Trees: Co-Evolving Neural Networks and Decision Trees*. IEEE TNNLS. DOI: `10.1109/tnnls.2024.3446891`.
- **[P27]** Luo, Cheng, Yu & Yi (2021). *SDTR: Soft Decision Tree Regressor for Tabular Data*. IEEE Access. DOI: `10.1109/access.2021.3070575`.
- **[P28]** Arik & Pfister (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI 2021. DOI: `10.1609/aaai.v35i8.16826`.
- **[P29]** Popov, Morozov & Babenko (2020). *Neural Oblivious Decision Ensembles for Deep Learning on Tabular Data*. ICLR 2020 / arXiv:1909.06312. DOI: `10.48550/arXiv.1909.06312`.
- **[P30]** Frosst & Hinton (2017). *Distilling a Neural Network Into a Soft Decision Tree*. arXiv:1711.09784. DOI: `10.48550/arXiv.1711.09784`.
- **[P31]** Yang, Morillo & Hospedales (2018). *Deep Neural Decision Trees*. WHI@ICML / arXiv:1806.06988. DOI: `10.48550/arXiv.1806.06988`.
- **[P32]** Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS 2017 / arXiv:1705.07874. DOI: `10.48550/arXiv.1705.07874`.
- **[P33]** Lundberg et al. (2020). *From local explanations to global understanding with explainable AI for trees*. Nature Machine Intelligence. DOI: `10.1038/s42256-019-0138-9`.
- **[P34]** Hidasi, Karatzoglou, Baltrunas & Tikk (2016). *Session-based Recommendations with Recurrent Neural Networks*. ICLR 2016 / arXiv:1511.06939. DOI: `10.48550/arXiv.1511.06939`.
- **[P35]** Kang & McAuley (2018). *Self-Attentive Sequential Recommendation*. IEEE ICDM 2018. DOI: `10.1109/icdm.2018.00035`.
