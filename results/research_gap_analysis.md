# Stage 2: Research Gap Analysis

**Project:** SeqVisionX — An Explainable Hybrid Platform for Intelligent Sequence Classification  
**Evidence Base:** 35 verified studies (`results/research_comparison.csv`) and Stage 1 REES46 dataset profiling (`results/stage1_dataset_profile.json`).

---

## 1. Systematic Gap Assessment (Dimensions A–G)

### A. Predicting Purchase Intention from Partial Browsing Sequences
- **Existing Approaches:** Requena et al. (2020, `[P07]`) evaluated $k$-gram + visibility graph motifs and LSTMs on fixed early windows ($k \le 10$ clicks) over coarse-grained symbolic sequences. In continuous time series, Early Time-Series Classification (ECTS) methods such as TEASER (`[P24]`) and the benchmarked algorithms in Renault et al. (`[P23]`) predict from growing prefixes.
- **Unresolved Limitations:** Clickstream early-intent works (`[P07]`) discard continuous prices, category hierarchies, and exact inter-event dwell deltas; meanwhile, ECTS literature (`[P23]`, `[P25]`) focuses on univariate/multivariate continuous sensor series rather than mixed categorical-numerical e-commerce event logs.
- **Verdict:** **Partially explored, but under-addressed for rich multi-attribute e-commerce sequences.**

### B. Evaluating Prediction at Multiple Sequence-Completion Stages (20%, 40%, 60%, 80%)
- **Existing Approaches:** Most REES46 and clickstream conversion papers—including Tokuç & Dağ (2025, `[P01]`), Wen et al. (2023, `[P06]`), and Wang & Kadıoğlu (2022, `[P08]`)—evaluate on complete sessions or trailing action windows rather than reporting precision-recall curves across progressive completion ratios (20%, 40%, 60%, 80%).
- **Unresolved Limitations:** Without multi-stage completion evaluation prioritizing PR-AUC under real imbalance (15.4:1 in REES46), practitioners cannot measure the earliness–accuracy trade-off or verify whether a model collapses at 20%–40% prefix length.
- **Verdict:** **Genuinely underexplored in imbalanced e-commerce clickstream benchmarks.**

### C. Explaining Individual Behavioural Events Contributing to Predictions
- **Existing Approaches:** Lundberg & Lee (`[P32]`) and Lundberg et al. (`[P33]`) provide KernelSHAP and exact TreeSHAP for tabular models. Bento et al. (2021, `[P19]`) introduced TimeSHAP for RNNs in fraud detection; Cheng et al. (`[P20]`), Hertel et al. (`[P21]`), and Mozolewski et al. (`[P22]`) advanced Shapley explanations for time-series Transformers; Nartriani & Setiadi (`[P05]`) applied SHAP/LIME to a Bi-LSTM CLV-proxy model on REES46.
- **Unresolved Limitations:** Clickstream studies rarely measure **explanation faithfulness** (perturbation correlation) or **cross-prefix consistency** (whether explanations stay coherent as a session progresses from 20% to 80%), and bidirectional models (`[P05]`) cannot explain causal real-time prefixes.
- **Verdict:** **Active XAI area, but prefix-consistent & faithfulness-audited clickstream event attribution is underexplored.**

### D. Combining Sequential Representations with Interpretable Decision-Tree Classification
- **Existing Approaches:** Neural decision trees—SDT (`[P30]`), DNDT (`[P31]`), NODE (`[P29]`), SDTR (`[P27]`), ANT (`[A4]`), NBDT (`[A3]`)—have been extensively studied on vision and static tabular datasets, as surveyed by Li et al. (2025, `[P26]`). In session recommendation, HySAR (`[P16]`) stacks session recommenders with GBDTs for next-item ranking, and Wang & Kadıoğlu (`[P08]`) feed discrete Seq2Pat patterns into LightGBM.
- **Unresolved Limitations:** Li et al. (`[P26]`) explicitly note that neural-tree architectures for sequential/temporal structured inputs remain scarce. Existing soft trees (`[P30]`, `[P31]`) either lose accuracy on complex inputs or explode exponentially ($\mathcal{O}(k^D)$ in DNDT), and non-differentiable stacking (`[P16]`) cannot backpropagate sequential representations jointly with tree routing.
- **Verdict:** **Strongest algorithmic research gap**—jointly training a causal sequential encoder + adaptive fusion + low-entropy differentiable tree head for imbalanced early purchase prediction.

### E. Cross-Dataset Evaluation Across Different E-Commerce Retailers
- **Existing Approaches:** Maher et al. (`[P17]`) and Bauer & Jannach (`[P16]`) test multi-dataset session *recommendation*, whereas nearly all binary clickstream purchase-prediction papers (`[P01]`, `[P05]`, `[P06]`, `[P07]`, `[P08]`, `[P13]`) validate on a single retailer dataset (often a small subset of REES46).
- **Unresolved Limitations:** Schema mismatches (e.g., REES46 explicit `user_session` + exact `price` vs Synerise RecSys 2025 multi-table event streams without `user_session` and quantized `price`, `[P15]`) prevent direct transfer evaluation without a canonical schema adapter.
- **Verdict:** **Genuinely underexplored for purchase-intention prediction.**

### F. Robustness to Noisy, Incomplete, and Imbalanced Clickstream Data
- **Existing Approaches:** Wang & Kadıoğlu (`[P08]`) and Suharman et al. (`[P10]`) address class imbalance (~4% positives), and Maher et al. (`[P17]`) highlight performance drops on long sessions with drift.
- **Unresolved Limitations:** Stage 1 inspection of REES46 revealed real-world logging outages (`2019-11-15` with 6.22M events and 0 purchases), 32.2% missing `category_code`, 60-day reused session UUIDs, and extreme bot accounts (`22,542` sessions/user). Standard benchmarks rarely isolate robustness to these real failure modes.
- **Verdict:** **Important practical and methodological gap.**

### G. Leakage-Safe Early Purchase Prediction
- **Existing Approaches:** Ji et al. (2023, `[P18]`) proved random/leave-one-out splits leak future interactions in recommender evaluation; Akasiadis et al. (`[P25]`) and Renault et al. (`[P23]`) exposed future-statistic z-normalization leakage in ECTS.
- **Unresolved Limitations:** Existing clickstream intent benchmarks frequently use random train/test splits (`[P08]`), bidirectional architectures (`[P05]`), or fail to verify customer-disjointness and pre-first-purchase prefix truncation when multiple purchases/events occur in long sessions.
- **Verdict:** **Critical methodological gap in clickstream conversion prediction.**

---

## 2. Research Gap Matrix

| Research Dimension | Existing Research | Remaining Limitation | Proposed Contribution | Evidence |
|---|---|---|---|---|
| **A & B. Multi-stage early prefix purchase prediction (20–80%)** | Fixed $k$-click windows (`[P07]`); full-session hybrid features (`[P01]`, `[P06]`); UCR sensor ECTS (`[P23]`, `[P24]`) | No standardized 20/40/60/80% prefix evaluation with PR-AUC on multi-attribute, severely imbalanced e-commerce logs | Leakage-free pre-purchase prefix benchmark at 20%, 40%, 60%, 80% completion prioritized by PR-AUC & F1 | `[P01]`, `[P07]`, `[P08]`, `[P23]`, Stage 1 profile |
| **C. Event-level & prefix-consistent explainability** | TreeSHAP (`[P33]`), TimeSHAP (`[P19]`), SHAPformer (`[P21]`), Bi-LSTM+SHAP (`[P05]`) | Perturbation explainers lack cross-prefix consistency audits; attention weights are rarely verified for faithfulness | Dual-level explanation (TimeSHAP-verified event attribution + tree/feature SHAP) audited for faithfulness & consistency across 20%→80% | `[P05]`, `[P19]`, `[P21]`, `[P22]`, `[P33]` |
| **D. Hybrid sequential + decision-tree learning** | Static neural trees (`[P27]`, `[P29]`, `[P30]`, `[P31]`); non-end-to-end stacking (`[P16]`); static Seq2Pat (`[P08]`) | Neural trees rarely handle variable-length sequential logs (`[P26]`); DNDT scales $\mathcal{O}(k^D)$; static GBDT loses end-to-end sequence representations | **SeqDT** (sequence-predicate tree) & **EASP-Net** (causal sequence encoder + prefix-gated adaptive fusion + low-entropy differentiable tree head) | `[P08]`, `[P16]`, `[P26]`, `[P27]`, `[P29]`, `[P30]`, `[P31]` |
| **E. Cross-dataset generalisation** | Single-dataset purchase prediction (`[P01]`, `[P06]`, `[P08]`); multi-dataset item recommendation (`[P17]`) | No unified canonical schema testing purchase-intent transfer across heterogeneous retailer event logs | Canonical inactivity-sessionized event schema & cross-dataset validation protocol (REES46 ↔ Synerise 2025 or secondary public e-commerce benchmark) | `[P01]`, `[P14]`, `[P15]`, `[P17]` |
| **F & G. Leakage-safe & anomaly-robust protocol** | Global-timeline leakage audit in RecSys (`[P18]`); z-norm leakage audit in ECTS (`[P25]`) | Random splits (`[P08]`), bidirectional models (`[P05]`), reused session UUIDs, and logging outages (`2019-11-15`) corrupt offline metrics | 4-barrier anti-leakage protocol (pre-purchase cut, 30-min re-sessionization, chronological + customer-disjoint split, train-only scalers) + outage-window ablation | `[P05]`, `[P08]`, `[P18]`, `[P25]`, Stage 1 profile |
