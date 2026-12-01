"""Singleton model & preprocessing artifact registry (loads once on startup, never retrains)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import torch

from src.models.easp_net import EASPNet
from src.models.gru_model import GRUSequenceClassifier
from src.models.lstm_model import LSTMSequenceClassifier
from src.models.transformer_model import TransformerSequenceClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelRegistry:
    """Lazy-cached loader for saved preprocessing scalers, vocabularies, models, and metrics."""

    def __init__(self, root: Path = PROJECT_ROOT) -> None:
        self.root = root
        self.loaded = False
        self.vocab: dict[str, dict[str, int]] = {}
        self.vocab_sizes: dict[str, int] = {}
        self.feature_cols: list[str] = []
        self.scaler: Any = None
        self.sklearn_models: dict[str, Any] = {}
        self.torch_models: dict[str, tuple[torch.nn.Module, dict[str, Any]]] = {}
        self.thresholds: dict[str, float] = {}
        self.metrics_cache: dict[str, Any] = {}

    def load_all(self) -> None:
        if self.loaded:
            return
        self.vocab = json.loads((self.root / "checkpoints" / "vocab" / "sequence_vocabs.json").read_text(encoding="utf-8"))
        self.vocab_sizes = {k: len(v) for k, v in self.vocab.items()}
        schema = json.loads((self.root / "checkpoints" / "scalers" / "feature_schema.json").read_text(encoding="utf-8"))
        self.feature_cols = schema["feature_cols"]
        self.scaler = joblib.load(self.root / "checkpoints" / "scalers" / "tabular_scaler.joblib")

        # Load experimental JSON summaries
        base_res = json.loads((self.root / "results" / "baseline_results.json").read_text(encoding="utf-8"))
        prop_res = json.loads((self.root / "results" / "proposed_results.json").read_text(encoding="utf-8"))

        for mname, info in base_res["models"].items():
            self.thresholds[mname] = float(info["val_metrics"]["threshold"])
            p = self.root / "checkpoints" / "baselines" / f"{mname}.joblib"
            if p.exists():
                self.sklearn_models[mname] = joblib.load(p)

        for mname, info in prop_res["models"].items():
            self.thresholds[mname] = float(info["val_metrics"]["threshold"])

        seqdt_p = self.root / "checkpoints" / "proposed" / "seqdt.joblib"
        if seqdt_p.exists():
            self.sklearn_models["seqdt"] = joblib.load(seqdt_p)

        for mname in ("easp_net", "gru", "lstm", "transformer"):
            pt_p = self.root / "checkpoints" / "proposed" / f"{mname}.pt"
            if pt_p.exists():
                ckpt = torch.load(pt_p, map_location="cpu", weights_only=False)
                cfg = ckpt["config"]
                ncfg = cfg["neural"]
                if mname == "easp_net":
                    ecfg = cfg["easp_net"]
                    model: torch.nn.Module = EASPNet(
                        ckpt["vocab_sizes"],
                        tabular_dim=ckpt["tabular_dim"],
                        d_model=int(ncfg["d_model"]),
                        hidden_dim=int(ncfg["hidden_dim"]),
                        num_layers=int(ncfg["num_layers"]),
                        dropout=float(ncfg["dropout"]),
                        max_seq_len=int(ncfg["max_seq_len"]),
                        bottleneck_dim=int(ecfg["bottleneck_dim"]),
                        num_trees=int(ecfg["num_trees"]),
                        tree_depth=int(ecfg["tree_depth"]),
                        backbone_type="gru",
                    )
                elif mname == "gru":
                    model = GRUSequenceClassifier(
                        ckpt["vocab_sizes"], d_model=int(ncfg["d_model"]),
                        hidden_dim=int(ncfg["hidden_dim"]), num_layers=int(ncfg["num_layers"]),
                        dropout=float(ncfg["dropout"]),
                    )
                elif mname == "lstm":
                    model = LSTMSequenceClassifier(
                        ckpt["vocab_sizes"], d_model=int(ncfg["d_model"]),
                        hidden_dim=int(ncfg["hidden_dim"]), num_layers=int(ncfg["num_layers"]),
                        dropout=float(ncfg["dropout"]),
                    )
                else:
                    model = TransformerSequenceClassifier(
                        ckpt["vocab_sizes"], max_seq_len=int(ncfg["max_seq_len"]),
                        d_model=int(ncfg["d_model"]), nhead=int(ncfg["nhead"]),
                        num_layers=int(ncfg["num_layers"]), dropout=float(ncfg["dropout"]),
                    )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                self.torch_models[mname] = (model, ckpt["train_info"])

        self.metrics_cache = {
            "baseline_results": base_res,
            "proposed_results": prop_res,
            "final_comparison": json.loads((self.root / "results" / "final_model_comparison.json").read_text(encoding="utf-8")),
            "statistical_significance": json.loads((self.root / "results" / "statistical_significance.json").read_text(encoding="utf-8")),
            "ablation_and_robustness": json.loads((self.root / "results" / "ablation_and_robustness.json").read_text(encoding="utf-8")),
            "cross_dataset": json.loads((self.root / "results" / "cross_dataset_evaluation.json").read_text(encoding="utf-8")),
            "explainability": json.loads((self.root / "results" / "explainability_summary.json").read_text(encoding="utf-8")),
        }
        self.loaded = True


registry = ModelRegistry()
