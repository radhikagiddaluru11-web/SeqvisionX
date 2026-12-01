# Phase 9 Completion Report: Evaluation, Ablations & Cross-Category Validation

**Completed:** 2026-12-01  
**Status:** PASSED (`3 passed in 4.03s`; runtime `1174.98s`, peak RSS `964.54 MB`)

---

## 1. Files Created
- `src/evaluation/compare_models.py`
- `src/evaluation/early_prediction.py`
- `src/evaluation/ablation.py`
- `src/evaluation/cross_dataset.py`
- `src/evaluation/generate_evaluation_report.py`
- `tests/test_evaluation.py`
- `results/final_model_comparison.csv`, `results/final_model_comparison.json`
- `results/statistical_significance.json`, `results/ablation_and_robustness.json`, `results/cross_dataset_evaluation.json`
- `results/evaluation_report.md`
- `visualizations/{pr_curves,roc_curves,early_prediction_curves,confusion_matrices_top4}.png`

## 2. Key Results & Decisions
- **Statistical Significance (`test_clean`):** `EASP-Net` outperforms `LightGBM` (`ΔPR-AUC=+0.01157, p<0.001`), `GRU` (`+0.01008, p<0.001`), and `Transformer` (`+0.00834, p<0.001`) at the 20% early stage, and leads overall in `F1` (`0.3296`) and `ROC-AUC` (`0.7131`), while `LightGBM` leads overall `PR-AUC` (`0.2688`) and 60%–80% stages.
- **Ablation Insight:** Removing the differentiable tree head while keeping the `GRU + Tabular MLP + Prefix-Aware Adaptive Gate` (`ablate_linear_head_no_tree`) reached `0.2757 PR-AUC` and `0.3337 F1` on the 80k ablation split, isolating the adaptive gate as the core accuracy driver while the tree head trades optimization ease for native leaf-path interpretability.
- **Cross-Dataset Status:** Synerise RecSys Challenge 2025 adapter (`harmonize_synerise_tables`) is implemented and unit-tested, and reported honestly as `NOT_RUN_MISSING_LOCAL_FILES`. Within-REES46 cross-category evaluation across 6 top-level categories completed cleanly.

## 3. Next Phase
Proceed to **Phase 10 — Backend Development (FastAPI)** (`api/`).
