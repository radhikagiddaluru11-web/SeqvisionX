"""Phase 13 Experiment A: Scientific Verification Gate & Zero-Shot Transfer Evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.evaluation.cross_dataset.dataset_compatibility import run_dataset_compatibility_audit
from src.evaluation.cross_dataset.feature_mapper import build_feature_mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CROSS_OUT_DIR = PROJECT_ROOT / "results" / "cross_dataset"


def run_zero_shot_v3_gate(out_dir: Path | str = CROSS_OUT_DIR) -> dict[str, Any]:
    """Evaluate whether frozen REES46 125-feature models can run zero-shot on Retailrocket.

    Never fabricates missing brand/price columns; explicitly rejects incompatible zero-shot inference.
    """
    fmap = build_feature_mapping(out_dir=out_dir)
    compat = run_dataset_compatibility_audit(out_dir=out_dir, feature_mapping_summary=fmap)

    status_code = "NOT_EVALUATED — INCOMPATIBLE_INPUT_OR_LABEL_SEMANTICS"
    models = ["stack_oof_lr", "ens_easp_lgb_xgb", "lgbm_v3", "easp_v3"]

    results = {
        "experiment": "Experiment A: Zero-Shot Transfer of Frozen 125-Feature REES46 Models",
        "external_dataset": "Retailrocket Recommender System Dataset",
        "compatibility_verdict": compat["compatibility_verdict"],
        "overall_status": status_code,
        "feature_mapping_counts": fmap["counts"],
        "blocking_reasons": [
            f"{fmap['counts']['unavailable_or_incompatible']}/125 schema_v3 features unavailable or semantically incompatible on Retailrocket",
            "Missing brand metadata (9 REES46 brand features cannot be constructed without fabrication)",
            "Obfuscated item property 790 ('n...') lacks documented currency/scaling compatible with REES46 USD prices (15 price features)",
            "REES46 integer taxonomy IDs, target priors, and EASPNetV3 vocabulary indices do not align with Retailrocket categories",
        ],
        "models": {
            m: {
                "status": status_code,
                "evaluated": False,
                "pr_auc": None,
                "roc_auc": None,
                "accuracy": None,
                "f1": None,
            }
            for m in models
        },
        "scientific_note": (
            "Zero-shot transfer on the shared domain-invariant behavioural subspace (83 directly mapped features) "
            "is evaluated transparently in Experiment B1 (`cross_domain_trainer.py`) without fabricating missing attributes."
        ),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "zero_shot_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
