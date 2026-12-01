# Phase 8 Completion Report: Explainable AI (XAI)

**Completed:** 2026-12-01  
**Status:** PASSED (`2 passed in 3.83s`; runtime `33.73s`, peak RSS `648.21 MB`)

---

## 1. Files Created
- `src/explainability/__init__.py`
- `src/explainability/shap_explainer.py`
- `src/explainability/sequence_explainer.py`
- `src/explainability/global_explainer.py`
- `tests/test_explainability.py`
- `results/explainability_summary.json`
- `results/explainability_report.md`
- `visualizations/explainability/{global_shap_lightgbm,global_shap_seqdt,easp_gate_by_completion,local_explanation_example}.png`

## 2. Key Quantitative Findings
- **Cross-Model SHAP Consistency:** Spearman rank correlation of global `mean(|TreeSHAP|)` on 2,000 stratified `test_clean` prefixes is `0.9159` (`LightGBM` vs `XGBoost`) and `0.7271` (`LightGBM` vs `SeqDT`).
- **Cross-Stage Consistency:** `LightGBM` `20%` vs `80%` global `|TreeSHAP|` rank correlation = `0.9462`.
- **EASP-Net Adaptive Gate & Tree Routing:** Sequence gate `g` shifts smoothly from `0.5239` at `20%` completion (relying more on sequential representation when summaries are sparse) to `0.4817` at `80%` completion (`tabular = 0.5183`), with sharp tree routing entropy (`0.0582`–`0.0675`).
- **Attention vs. Perturbation Faithfulness:** Mean Spearman correlation between EASP-Net attention weights and leave-one-event-out probability drops (`n=120`) is `0.282`, reinforcing why attention alone must be paired with perturbation/SHAP verification.
- **Verified Counterfactuals:** Adding one focal-product `view -> cart` event shifts example low-confidence sessions across the decision threshold (e.g., `0.463 -> 0.832`, `0.567 -> 0.824`).

## 3. Next Phase
Proceed to **Phase 9 — Model Evaluation & Validation** (`src/evaluation/`).
