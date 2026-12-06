"""Phase 16 Central Model Registry with Lazy Loading, Strict Validation, and Zero Fallback."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from src.models.domain_invariant.catalogue_adapter import ALL_CATALOGUE_COLS
from src.models.domain_invariant.domain_invariant_model import DomainInvariantEASPNet
from src.models.domain_invariant.feature_schema import CANONICAL_83_COLS, CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS
from src.optimization.optimized_models import EASPNetV2


PROJECT_ROOT = Path(__file__).resolve().parents[3]
P10_DIR = PROJECT_ROOT / "checkpoints" / "optimization" / "phase10"
RR_DIR = PROJECT_ROOT / "checkpoints" / "external" / "retailrocket"
P15_DIR = PROJECT_ROOT / "checkpoints" / "domain_invariant" / "phase15"
VOCAB_PATH = PROJECT_ROOT / "checkpoints" / "vocab" / "sequence_vocabs.json"


class ModelRegistryError(Exception):
    """Base error for model lookup/loading issues."""


class ModelNotFoundError(ModelRegistryError):
    """Raised when a model ID is not registered."""


class ModelUnavailableError(ModelRegistryError):
    """Raised when a registered model's checkpoint is absent or unpersisted."""


class CheckpointValidationError(ModelRegistryError):
    """Raised when a checkpoint fails integrity or feature-dimension verification."""


class SchemaIncompatibleError(ModelRegistryError):
    """Raised when input features fail strict model schema validation."""


@dataclass
class ModelSpec:
    model_id: str
    model_version: str
    model_family: str
    dataset_domain: str
    feature_schema_version: str
    required_features: list[str]
    optional_features: list[str]
    checkpoint_location: str
    checkpoint_paths: dict[str, Path]
    preprocessing_config: dict[str, Any]
    calibration_config: dict[str, Any]
    supported_prefix_stages: list[int]
    explainability_support: dict[str, Any]
    validation_thresholds: dict[str, float]
    validation_evidence: dict[str, Any]
    recommended_default_for: list[str] = field(default_factory=list)
    model_status: str = "available"


class Phase16ModelRegistry:
    """Lazy-cached, checkpoint-validated registry across Phase 10, Phase 13, and Phase 15."""

    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = Path(root)
        self._lock = threading.Lock()
        self._specs: dict[str, ModelSpec] = {}
        self._loaded_bundles: dict[str, dict[str, Any]] = {}
        self._vocabs: dict[str, dict[str, int]] | None = None
        self._schema_v3_cols: list[str] | None = None
        self._rr_101_cols: list[str] | None = None
        self._initialized = False

    def _load_static_schemas(self) -> None:
        if self._vocabs is None:
            self._vocabs = json.loads((self.root / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
        if self._schema_v3_cols is None:
            s3 = json.loads((self.root / "checkpoints" / "optimization" / "phase10" / "feature_schema_v3.json").read_text(encoding="utf-8"))
            self._schema_v3_cols = [str(c) for c in s3["v3_pruned_cols"]]
        if self._rr_101_cols is None:
            rr_pt = self.root / "checkpoints" / "external" / "retailrocket" / "rr_easp_net_v3.pt"
            if rr_pt.exists():
                ck = torch.load(rr_pt, map_location="cpu", weights_only=False)
                self._rr_101_cols = [str(c) for c in ck["feat_cols"]]
            else:
                self._rr_101_cols = list(CANONICAL_83_COLS)

    def ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self._load_static_schemas()
            assert self._schema_v3_cols is not None and self._rr_101_cols is not None
            canon_83 = list(CANONICAL_83_COLS)
            no_clk_78 = list(CANONICAL_BEHAVIOUR_NO_CLOCK_78_COLS)
            cat_42 = list(ALL_CATALOGUE_COLS)
            v3_125 = self._schema_v3_cols
            rr_101 = self._rr_101_cols

            p10_dir = self.root / "checkpoints" / "optimization" / "phase10"
            rr_dir = self.root / "checkpoints" / "external" / "retailrocket"
            p15_dir = self.root / "checkpoints" / "domain_invariant" / "phase15"

            # Register Phase 15 Domain-Invariant models (seqvisionx-di-v15.1)
            self._specs["di_stack_oof_lr_83"] = ModelSpec(
                model_id="di_stack_oof_lr_83",
                model_version="seqvisionx-di-v15.1",
                model_family="domain_invariant_phase15",
                dataset_domain="rees46",
                feature_schema_version="canonical_83",
                required_features=canon_83,
                optional_features=[],
                checkpoint_location="checkpoints/domain_invariant/phase15/rees_di_stacker_lr.joblib",
                checkpoint_paths={
                    "stacker": p15_dir / "rees_di_stacker_lr.joblib",
                    "lgbm": p15_dir / "rees_di_lgbm.joblib",
                    "xgb": p15_dir / "rees_di_xgb.joblib",
                    "easp": p15_dir / "rees_di_easp.pt",
                    "adapter": p15_dir / "rees_canonical83_adapter.joblib",
                },
                preprocessing_config={"tabular_trees": "unscaled_float32_83", "easp": "DomainInvariantFeatureAdapter_RobustScaler_clipped_20"},
                calibration_config={"supported": ["uncalibrated", "platt", "isotonic", "prior_odds"], "recommended": "platt"},
                supported_prefix_stages=[20, 40, 60, 80],
                explainability_support={"supported": True, "methods": ["TreeSHAP", "GaussLegendre_IG", "OOF_Logit_Stacker_Unrolling"], "event_level": True},
                validation_thresholds={"val_f1_opt": 0.151854, "val_acc_opt": 0.471},
                validation_evidence={"val_pr_auc": 0.285587, "val_roc_auc": 0.707055},
                recommended_default_for=["canonical_83:rees46", "cross_merchant_behavioural_rees46"],
            )

            self._specs["rr_di_stack_oof_lr_83"] = ModelSpec(
                model_id="rr_di_stack_oof_lr_83",
                model_version="seqvisionx-di-v15.1",
                model_family="domain_invariant_phase15",
                dataset_domain="retailrocket",
                feature_schema_version="canonical_83",
                required_features=canon_83,
                optional_features=[],
                checkpoint_location="checkpoints/domain_invariant/phase15/rr_di_stacker_lr.joblib",
                checkpoint_paths={
                    "stacker": p15_dir / "rr_di_stacker_lr.joblib",
                    "lgbm": p15_dir / "rr_di_lgbm.joblib",
                    "xgb": p15_dir / "rr_di_xgb.joblib",
                    "easp": p15_dir / "rr_di_easp.pt",
                    "adapter": p15_dir / "rr_canonical83_adapter.joblib",
                },
                preprocessing_config={"tabular_trees": "unscaled_float32_83", "easp": "DomainInvariantFeatureAdapter_RobustScaler_clipped_20"},
                calibration_config={"supported": ["uncalibrated", "platt", "isotonic", "prior_odds"], "recommended": "platt"},
                supported_prefix_stages=[20, 40, 60, 80],
                explainability_support={"supported": True, "methods": ["TreeSHAP", "GaussLegendre_IG", "OOF_Logit_Stacker_Unrolling"], "event_level": True},
                validation_thresholds={"val_f1_opt": 0.207473, "val_acc_opt": 0.580},
                validation_evidence={"val_pr_auc": 0.297961, "val_roc_auc": 0.776124},
                recommended_default_for=["canonical_83:retailrocket", "cross_merchant_behavioural_retailrocket"],
            )

            self._specs["joint_stack_oof_lr_83"] = ModelSpec(
                model_id="joint_stack_oof_lr_83",
                model_version="seqvisionx-di-v15.1",
                model_family="domain_invariant_phase15",
                dataset_domain="joint_rees46_retailrocket",
                feature_schema_version="canonical_83",
                required_features=canon_83,
                optional_features=[],
                checkpoint_location="checkpoints/domain_invariant/phase15/joint_di_stacker_lr.joblib",
                checkpoint_paths={
                    "stacker": p15_dir / "joint_di_stacker_lr.joblib",
                    "lgbm": p15_dir / "joint_di_lgbm.joblib",
                    "xgb": p15_dir / "joint_di_xgb.joblib",
                    "easp": p15_dir / "joint_di_easp.pt",
                    "adapter": p15_dir / "joint_canonical83_adapter.joblib",
                },
                preprocessing_config={"tabular_trees": "unscaled_float32_83", "easp": "Joint_DomainInvariantFeatureAdapter_RobustScaler"},
                calibration_config={"supported": ["uncalibrated", "platt", "isotonic", "prior_odds"], "recommended": "platt", "warning": "requires_domain_recalibration_on_new_merchant"},
                supported_prefix_stages=[20, 40, 60, 80],
                explainability_support={"supported": True, "methods": ["TreeSHAP", "GaussLegendre_IG", "OOF_Logit_Stacker_Unrolling"], "event_level": True},
                validation_thresholds={"val_f1_opt": 0.145, "val_acc_opt": 0.480},
                validation_evidence={"rees46_val_pr_auc": 0.27830, "retailrocket_val_pr_auc": 0.28501, "shap_rank_alignment_rho": 0.97897},
                recommended_default_for=["cold_start_multi_merchant_only"],
            )

            for mid, dom, ck_name, ad_name, f1_th, acc_th, pr in [
                ("di_lgbm_83", "rees46", "rees_di_lgbm.joblib", "rees_canonical83_adapter.joblib", 0.151299, 0.456, 0.287191),
                ("rr_di_lgbm_83", "retailrocket", "rr_di_lgbm.joblib", "rr_canonical83_adapter.joblib", 0.159136, 0.547, 0.291552),
                ("joint_di_lgbm_83", "joint_rees46_retailrocket", "joint_di_lgbm.joblib", "joint_canonical83_adapter.joblib", 0.123569, 0.430, 0.276242),
            ]:
                self._specs[mid] = ModelSpec(
                    model_id=mid,
                    model_version="seqvisionx-di-v15.1",
                    model_family="domain_invariant_phase15",
                    dataset_domain=dom,
                    feature_schema_version="canonical_83",
                    required_features=canon_83,
                    optional_features=[],
                    checkpoint_location=f"checkpoints/domain_invariant/phase15/{ck_name}",
                    checkpoint_paths={"lgbm": p15_dir / ck_name, "adapter": p15_dir / ad_name},
                    preprocessing_config={"tabular_trees": "unscaled_float32_83"},
                    calibration_config={"supported": ["uncalibrated", "platt", "isotonic", "prior_odds"], "recommended": "platt"},
                    supported_prefix_stages=[20, 40, 60, 80],
                    explainability_support={"supported": True, "methods": ["TreeSHAP"], "event_level": False},
                    validation_thresholds={"val_f1_opt": f1_th, "val_acc_opt": acc_th},
                    validation_evidence={"val_pr_auc": pr},
                )

            self._specs["di_easp_net_83"] = ModelSpec(
                model_id="di_easp_net_83",
                model_version="seqvisionx-di-v15.1",
                model_family="domain_invariant_phase15",
                dataset_domain="rees46",
                feature_schema_version="canonical_83",
                required_features=canon_83,
                optional_features=[],
                checkpoint_location="checkpoints/domain_invariant/phase15/rees_di_easp.pt",
                checkpoint_paths={"easp": p15_dir / "rees_di_easp.pt", "adapter": p15_dir / "rees_canonical83_adapter.joblib"},
                preprocessing_config={"easp": "DomainInvariantFeatureAdapter_RobustScaler_clipped_20"},
                calibration_config={"supported": ["uncalibrated", "prior_odds"], "recommended": "prior_odds"},
                supported_prefix_stages=[20, 40, 60, 80],
                explainability_support={"supported": True, "methods": ["GaussLegendre_IG"], "event_level": True},
                validation_thresholds={"val_f1_opt": 0.134527, "val_acc_opt": 0.479},
                validation_evidence={"val_pr_auc": 0.275989, "val_roc_auc": 0.696211},
            )

            self._specs["rees_di_easp_catalogue_adapter"] = ModelSpec(
                model_id="rees_di_easp_catalogue_adapter",
                model_version="seqvisionx-di-v15.1",
                model_family="domain_invariant_phase15",
                dataset_domain="rees46",
                feature_schema_version="canonical_83_plus_optional_catalogue42",
                required_features=canon_83,
                optional_features=cat_42,
                checkpoint_location="checkpoints/domain_invariant/phase15/rees_di_easp_catalogue_adapter.pt",
                checkpoint_paths={"easp": p15_dir / "rees_di_easp_catalogue_adapter.pt", "adapter": p15_dir / "rees_canonical83_adapter.joblib"},
                preprocessing_config={"behavioural": "canonical_83", "catalogue_adapter": "gated_optional_42_zero_invariant"},
                calibration_config={"supported": ["uncalibrated", "prior_odds"], "recommended": "prior_odds"},
                supported_prefix_stages=[20, 40, 60, 80],
                explainability_support={"supported": True, "methods": ["GaussLegendre_IG_With_Catalogue_Gate"], "event_level": True},
                validation_thresholds={"val_f1_opt": 0.148, "val_acc_opt": 0.460},
                validation_evidence={"val_pr_auc_full_catalogue": 0.29617, "val_pr_auc_catalogue_unavailable": 0.26481},
            )

            # Clock-free 78 benchmark: documented explicitly as unpersisted checkpoint (no silent fallback/retraining)
            self._specs["di_lgbm_78_no_clock_shortcuts"] = ModelSpec(
                model_id="di_lgbm_78_no_clock_shortcuts",
                model_version="seqvisionx-di-v15.1",
                model_family="domain_invariant_phase15_clock_free",
                dataset_domain="cross_domain",
                feature_schema_version="clock_free_78",
                required_features=no_clk_78,
                optional_features=[],
                checkpoint_location="checkpoints/domain_invariant/phase15/di_lgbm_78_no_clock_shortcuts.joblib (not_persisted_in_phase15)",
                checkpoint_paths={"lgbm": p15_dir / "di_lgbm_78_no_clock_shortcuts.joblib"},
                preprocessing_config={"tabular_trees": "unscaled_float32_78_no_utc_clock"},
                calibration_config={"supported": ["uncalibrated", "prior_odds"], "recommended": "prior_odds"},
                supported_prefix_stages=[20, 40, 60, 80],
                explainability_support={"supported": False, "reason": "Checkpoint not persisted during Phase 15; zero-retrain policy forbids retraining on load"},
                validation_thresholds={"val_f1_opt": 0.15, "val_acc_opt": 0.45},
                validation_evidence={"zeroshot_rees_to_rr_roc_auc": 0.75865, "zeroshot_rr_to_rees_roc_auc": 0.66002},
                model_status="unavailable_checkpoint_not_persisted",
            )

            # Phase 10 REES46 Native Models (125 features)
            p10_meta = {
                "stack_oof_lr": (0.155318, 0.4525, 0.3440, 0.7648, "p10_meta_stacker_lr.joblib", ["REES46_125"]),
                "stack_oof_lgb": (0.157346, 0.471, 0.3431, 0.7649, "p10_meta_stacker_lgb.joblib", []),
                "ens_easp_lgb_xgb": (0.155978, 0.480, 0.3420, 0.7619, "p10_lgbm_v3.joblib", []),
                "lgbm_v3": (0.143322, 0.463, 0.3386, 0.7603, "p10_lgbm_v3.joblib", []),
                "easp_v3": (0.172831, 0.489, 0.3337, 0.7564, "p10_easp_net_v3.pt", []),
            }
            for mid, (f1_th, acc_th, pr, roc, ck_main, rec_for) in p10_meta.items():
                paths: dict[str, Path] = {"scaler": p10_dir / "tabular_scaler_v3.joblib"}
                if mid in ("stack_oof_lr", "stack_oof_lgb"):
                    paths["stacker"] = p10_dir / ck_main
                    paths["lgbm"] = p10_dir / "p10_lgbm_v3.joblib"
                    paths["xgb"] = p10_dir / "p10_xgb_v3.joblib"
                    paths["prefix_lgbm"] = p10_dir / "p10_lgb_prefix_specific_v3.joblib"
                    paths["easp"] = p10_dir / "p10_easp_net_v3.pt"
                elif mid == "ens_easp_lgb_xgb":
                    paths["lgbm"] = p10_dir / "p10_lgbm_v3.joblib"
                    paths["xgb"] = p10_dir / "p10_xgb_v3.joblib"
                    paths["easp"] = p10_dir / "p10_easp_net_v3.pt"
                elif mid == "lgbm_v3":
                    paths["lgbm"] = p10_dir / "p10_lgbm_v3.joblib"
                elif mid == "easp_v3":
                    paths["easp"] = p10_dir / "p10_easp_net_v3.pt"

                xai_sup = {
                    "supported": mid in ("stack_oof_lr", "stack_oof_lgb", "ens_easp_lgb_xgb", "lgbm_v3", "easp_v3"),
                    "methods": (
                        ["TreeSHAP", "GaussLegendre_IG", "OOF_Logit_Linear_Unrolling"] if mid == "stack_oof_lr"
                        else ["TreeSHAP", "GaussLegendre_IG", "Probability_Weighted_0.2_0.4_0.4"] if mid == "ens_easp_lgb_xgb"
                        else ["TreeSHAP"] if mid in ("lgbm_v3", "stack_oof_lgb")
                        else ["GaussLegendre_IG"]
                    ),
                    "event_level": mid != "lgbm_v3",
                }
                self._specs[mid] = ModelSpec(
                    model_id=mid,
                    model_version="phase10-v3.0",
                    model_family="rees46_phase10",
                    dataset_domain="rees46",
                    feature_schema_version="rees46_v3_125",
                    required_features=v3_125,
                    optional_features=[],
                    checkpoint_location=f"checkpoints/optimization/phase10/{ck_main}",
                    checkpoint_paths=paths,
                    preprocessing_config={"gbdt": "unscaled_float32_125", "easp": "RobustScaler_v3_clipped_20_and_5stream_seq"},
                    calibration_config={"supported": ["uncalibrated", "platt", "isotonic", "prior_odds"], "recommended": "platt"},
                    supported_prefix_stages=[20, 40, 60, 80],
                    explainability_support=xai_sup,
                    validation_thresholds={"val_f1_opt": f1_th, "val_acc_opt": acc_th},
                    validation_evidence={"test_clean_pr_auc": pr, "test_clean_roc_auc": roc},
                    recommended_default_for=rec_for,
                )

            # Phase 13 Retailrocket Native Models (101 features)
            rr_meta = {
                "rr_stack_oof_lr": (0.178087, 0.626, 0.313932, 0.803062, "rr_meta_stacker_lr.joblib", ["RETAILROCKET_101"]),
                "rr_ens_easp_lgb_xgb": (0.163974, 0.562, 0.310262, 0.798945, "rr_lgbm_v3.joblib", []),
                "rr_prefix_lgbm": (0.18598, 0.571, 0.309569, 0.799257, "rr_prefix_lgbm_v3.joblib", []),
                "rr_easp_net": (0.149126, 0.541, 0.293645, 0.786112, "rr_easp_net_v3.pt", []),
                "rr_lgbm_v3": (0.157469, 0.477, 0.302086, 0.795004, "rr_lgbm_v3.joblib", []),
            }
            for mid, (f1_th, acc_th, pr, roc, ck_main, rec_for) in rr_meta.items():
                r_paths: dict[str, Path] = {}
                if mid == "rr_stack_oof_lr":
                    r_paths = {
                        "stacker": rr_dir / "rr_meta_stacker_lr.joblib",
                        "lgbm": rr_dir / "rr_lgbm_v3.joblib",
                        "xgb": rr_dir / "rr_xgb_v3.joblib",
                        "prefix_lgbm": rr_dir / "rr_prefix_lgbm_v3.joblib",
                        "easp": rr_dir / "rr_easp_net_v3.pt",
                    }
                elif mid == "rr_ens_easp_lgb_xgb":
                    r_paths = {"lgbm": rr_dir / "rr_lgbm_v3.joblib", "xgb": rr_dir / "rr_xgb_v3.joblib", "easp": rr_dir / "rr_easp_net_v3.pt"}
                elif mid == "rr_prefix_lgbm":
                    r_paths = {"prefix_lgbm": rr_dir / "rr_prefix_lgbm_v3.joblib"}
                elif mid == "rr_easp_net":
                    r_paths = {"easp": rr_dir / "rr_easp_net_v3.pt"}
                elif mid == "rr_lgbm_v3":
                    r_paths = {"lgbm": rr_dir / "rr_lgbm_v3.joblib"}

                self._specs[mid] = ModelSpec(
                    model_id=mid,
                    model_version="phase13-rr-v3.0",
                    model_family="retailrocket_phase13",
                    dataset_domain="retailrocket",
                    feature_schema_version="retailrocket_native_101",
                    required_features=rr_101,
                    optional_features=[],
                    checkpoint_location=f"checkpoints/external/retailrocket/{ck_main}",
                    checkpoint_paths=r_paths,
                    preprocessing_config={"gbdt": "unscaled_float32_101_or_compatible", "easp": "unscaled_zero_clipped_plus_rr_vocab"},
                    calibration_config={"supported": ["uncalibrated", "prior_odds"], "recommended": "prior_odds"},
                    supported_prefix_stages=[20, 40, 60, 80],
                    explainability_support={"supported": mid in ("rr_lgbm_v3", "rr_easp_net", "rr_ens_easp_lgb_xgb", "rr_stack_oof_lr"), "methods": ["TreeSHAP", "GaussLegendre_IG"], "event_level": mid in ("rr_easp_net", "rr_ens_easp_lgb_xgb", "rr_stack_oof_lr")},
                    validation_thresholds={"val_f1_opt": f1_th, "val_acc_opt": acc_th},
                    validation_evidence={"val_pr_auc": pr, "val_roc_auc": roc},
                    recommended_default_for=rec_for,
                )

            # Verify initial file status for every spec
            for spec in self._specs.values():
                if spec.model_status == "available":
                    for p in spec.checkpoint_paths.values():
                        if not p.exists() or p.stat().st_size == 0:
                            spec.model_status = "invalid_checkpoint"
                            break

            self._initialized = True

    def get_default_model_id(self, schema_family: str | None = None, merchant_domain: str | None = None) -> tuple[str, str]:
        """Select evidence-based default without blindly promoting joint over domain-local models."""
        env_default = os.getenv("SEQVISIONX_DEFAULT_MODEL", "").strip()
        self.ensure_initialized()
        if env_default and env_default in self._specs and self._specs[env_default].model_status == "available":
            return env_default, "configured_via_SEQVISIONX_DEFAULT_MODEL"

        dom = (merchant_domain or "").lower().strip()
        fam = (schema_family or "").upper().strip()

        if fam == "REES46_125":
            return "stack_oof_lr", "Phase 10/14 highest PR-AUC REES46 champion (0.3440 test_clean PR-AUC) for full 125-feature REES46 data."
        if fam == "RETAILROCKET_101":
            return "rr_stack_oof_lr", "Phase 13/14 Retailrocket native champion (0.3139 val / 0.2647 test PR-AUC) for 101-feature Retailrocket data."
        if dom == "retailrocket":
            return "rr_di_stack_oof_lr_83", "Phase 15 evidence: domain-local Retailrocket 83-feature stacker (0.29796 PR-AUC) outperforms joint stacker (0.28501)."
        if dom == "rees46" or not dom:
            return "di_stack_oof_lr_83", "Phase 15 evidence: domain-local REES46 83-feature stacker (0.28559 PR-AUC) outperforms joint stacker (0.27830)."
        return "joint_stack_oof_lr_83", "New/custom merchant without domain-local calibration: Phase 15 joint 83-feature stacker selected for cross-domain cold start (recalibration recommended)."

    def list_models(self) -> list[ModelSpec]:
        self.ensure_initialized()
        return list(self._specs.values())

    def get_spec(self, model_id: str) -> ModelSpec:
        self.ensure_initialized()
        if model_id not in self._specs:
            raise ModelNotFoundError(f"Unknown model_id '{model_id}'. Call GET /api/v1/seqvisionx/models for valid IDs.")
        return self._specs[model_id]

    def _validate_checkpoint_file(self, p: Path) -> None:
        n = p.name.lower()
        if any(n.endswith(s) for s in (".tmp", ".part", ".partial", ".lock")) or n.startswith("._"):
            raise CheckpointValidationError(f"Refusing temporary/partial checkpoint file: {p.name}")
        if not p.exists() or p.stat().st_size == 0:
            raise ModelUnavailableError(f"Checkpoint file missing or empty: {p.name}")

    def _load_easp_v2_or_v3(self, pt_path: Path, vocab_sizes_fallback: dict[str, int]) -> tuple[EASPNetV2, float, list[str]]:
        self._validate_checkpoint_file(pt_path)
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        state = ck["state_dict"]
        feat_cols = [str(c) for c in ck["feat_cols"]]
        if "completion_ratio" in feat_cols:
            raise CheckpointValidationError("Forbidden leakage feature 'completion_ratio' found in checkpoint feat_cols.")
        vs = ck.get("vocab_sizes", vocab_sizes_fallback)
        d_model = int(state["seq_encoder.proj.0.weight"].shape[0])
        hidden_dim = int(state["rnn.weight_hh_l0"].shape[1])
        bottleneck_dim = int(state["bottleneck.0.weight"].shape[0])
        num_trees = int(state["tree_head.node_weights"].shape[0])
        tree_depth = int(round(np.log2(state["tree_head.leaf_logits"].shape[1])))
        mod = EASPNetV2(
            vocab_sizes={k: int(v) for k, v in vs.items()},
            tabular_dim=len(feat_cols),
            d_model=d_model,
            hidden_dim=hidden_dim,
            num_layers=1,
            dropout=0.20,
            max_seq_len=50,
            bottleneck_dim=bottleneck_dim,
            num_trees=num_trees,
            tree_depth=tree_depth,
            use_tree_head=True,
            tree_residual_weight=0.5,
        )
        mod.load_state_dict(state)
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod, float(ck.get("best_tau", 0.35)), feat_cols

    def _load_di_easp(self, pt_path: Path, use_cat: bool) -> tuple[DomainInvariantEASPNet, float]:
        self._validate_checkpoint_file(pt_path)
        ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        state = ck["state_dict"]
        behav_dim = int(ck.get("behav_dim", 83))
        if behav_dim != len(CANONICAL_83_COLS):
            raise CheckpointValidationError(f"Expected behav_dim=83, found {behav_dim}")
        cat_dim = int(ck.get("cat_dim", 42))
        mod = DomainInvariantEASPNet(
            behav_dim=behav_dim,
            cat_dim=cat_dim,
            d_model=64,
            hidden_dim=64,
            dropout=0.20,
            max_seq_len=50,
            bottleneck_dim=24,
            num_trees=4,
            tree_depth=3,
            use_catalogue_adapter=use_cat,
        )
        mod.load_state_dict(state)
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod, float(ck.get("tau", 0.35))

    def get_loaded_model(self, model_id: str) -> dict[str, Any]:
        """Lazy-load, validate, and cache a registered model bundle. Never silently falls back."""
        spec = self.get_spec(model_id)
        if spec.model_status == "unavailable_checkpoint_not_persisted":
            raise ModelUnavailableError(
                f"Model '{model_id}' is registered as an experimental Phase 15 benchmark but has no persisted checkpoint on disk; "
                "Phase 16 zero-retrain policy forbids training or silently substituting a different model."
            )
        if spec.model_status != "available":
            raise ModelUnavailableError(f"Model '{model_id}' status is '{spec.model_status}'.")

        with self._lock:
            if model_id in self._loaded_bundles:
                return self._loaded_bundles[model_id]

            assert self._vocabs is not None
            vocab_sizes = {k: len(v) for k, v in self._vocabs.items()}
            bundle: dict[str, Any] = {"spec": spec, "vocabs": self._vocabs}

            for key, path in spec.checkpoint_paths.items():
                self._validate_checkpoint_file(path)
                if key in ("lgbm", "xgb", "prefix_lgbm", "stacker", "scaler", "adapter"):
                    obj = joblib.load(path)
                    # Schema / dimension verification
                    if key in ("lgbm", "xgb") and hasattr(obj, "n_features_in_"):
                        if int(obj.n_features_in_) != len(spec.required_features):
                            raise CheckpointValidationError(
                                f"Feature count mismatch in {path.name}: {obj.n_features_in_} vs {len(spec.required_features)}"
                            )
                    if key == "prefix_lgbm" and isinstance(obj, dict):
                        for st in ("20%", "40%", "60%", "80%"):
                            if st not in obj:
                                raise CheckpointValidationError(f"Prefix dictionary missing stage '{st}' in {path.name}")
                    bundle[key] = obj
                elif key == "easp":
                    if spec.model_family.startswith("domain_invariant"):
                        use_cat = model_id == "rees_di_easp_catalogue_adapter"
                        mod, tau = self._load_di_easp(path, use_cat=use_cat)
                        bundle["easp"] = mod
                        bundle["tau"] = tau
                    else:
                        mod, tau, feat_cols = self._load_easp_v2_or_v3(path, vocab_sizes)
                        if feat_cols != spec.required_features:
                            raise CheckpointValidationError(f"EASP checkpoint feat_cols mismatch for {model_id}")
                        bundle["easp"] = mod
                        bundle["tau"] = tau

            self._loaded_bundles[model_id] = bundle
            return bundle

    def validate_feature_columns(self, model_id: str, available_columns: list[str] | set[str]) -> tuple[bool, list[str]]:
        spec = self.get_spec(model_id)
        avail = set(available_columns)
        missing = [c for c in spec.required_features if c not in avail]
        return len(missing) == 0, missing


phase16_registry = Phase16ModelRegistry()
