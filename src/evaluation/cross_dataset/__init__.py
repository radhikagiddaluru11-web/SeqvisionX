"""Phase 13: Cross-Dataset Generalisation & External Validation Framework.

Re-exports legacy Phase 9 adapter symbols from sibling `src/evaluation/cross_dataset.py`
so existing imports remain backward-compatible alongside Phase 13 submodules.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_LEGACY_MOD_PATH = Path(__file__).resolve().parent.parent / "cross_dataset.py"
if _LEGACY_MOD_PATH.exists():
    _spec = importlib.util.spec_from_file_location("src.evaluation._legacy_cross_dataset", _LEGACY_MOD_PATH)
    if _spec is not None and _spec.loader is not None:
        _legacy_mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_legacy_mod)
        harmonize_synerise_tables = _legacy_mod.harmonize_synerise_tables
        run_cross_dataset_and_domain_eval = _legacy_mod.run_cross_dataset_and_domain_eval

__all__ = [
    "harmonize_synerise_tables",
    "run_cross_dataset_and_domain_eval",
]
