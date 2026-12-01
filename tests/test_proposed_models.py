"""Unit and integration tests for Phase 7 models (SeqDT, GRU, LSTM, Transformer, EASP-Net)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.models.easp_net import EASPNet, focal_bce_with_logits
from src.models.gru_model import GRUSequenceClassifier
from src.models.lstm_model import LSTMSequenceClassifier
from src.models.seqdt import SeqDTClassifier
from src.models.transformer_model import TransformerSequenceClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_seqdt_training_and_rule_path() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(300, 8)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0.8).astype(int)
    plens = rng.integers(1, 20, size=300).astype(np.float32)

    clf = SeqDTClassifier(max_depth=4, min_samples_leaf=15, ccp_alpha=0.0, random_state=42)
    clf.fit(X[:200], y[:200], plens[:200], X[200:], y[200:], feature_names=[f"feat_{i}" for i in range(8)])
    probs = clf.predict_proba(X[200:])
    assert probs.shape == (100, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    path = clf.explain_decision_path(X[200])
    assert len(path) >= 1 and path[-1]["is_leaf"] is True


def test_torch_models_forward_and_backward() -> None:
    vocab_sizes = {"event_type": 3, "category_l1": 10, "category_l2": 20, "brand": 30}
    B, L, D_tab = 8, 12, 16
    ev = torch.randint(1, 3, (B, L))
    c1 = torch.randint(1, 10, (B, L))
    c2 = torch.randint(1, 20, (B, L))
    br = torch.randint(1, 30, (B, L))
    cont = torch.rand(B, L, 4)
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[:, -3:] = False
    tab = torch.randn(B, D_tab)
    plen = torch.full((B,), 9.0)
    tgt = torch.randint(0, 2, (B,)).float()

    for m in [
        GRUSequenceClassifier(vocab_sizes, d_model=16, hidden_dim=16, num_layers=1),
        LSTMSequenceClassifier(vocab_sizes, d_model=16, hidden_dim=16, num_layers=1),
        TransformerSequenceClassifier(vocab_sizes, max_seq_len=L, d_model=16, nhead=4, num_layers=1),
    ]:
        out = m(ev, c1, c2, br, cont, mask)
        assert out["logits"].shape == (B,)
        assert torch.allclose(out["alpha"].sum(dim=-1), torch.ones(B), atol=1e-4)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out["logits"], tgt)
        loss.backward()

    easp = EASPNet(vocab_sizes, tabular_dim=D_tab, d_model=16, hidden_dim=16, num_layers=1, max_seq_len=L, bottleneck_dim=8, num_trees=2, tree_depth=2)
    out = easp(ev, c1, c2, br, cont, mask, tab, plen, tau=0.5)
    assert out["logits"].shape == (B,)
    assert out["leaf_probs"].shape == (B, 2, 4)
    assert out["gate"].shape == (B, 16)
    loss = focal_bce_with_logits(out["logits"], tgt, pos_weight=5.0) + 0.01 * out["entropy_loss"]
    loss.backward()


def test_real_proposed_results_and_checkpoints_exist() -> None:
    p = PROJECT_ROOT / "results" / "proposed_results.json"
    assert p.exists(), "Run Phase 7 train_proposed first."
    data = json.loads(p.read_text(encoding="utf-8"))
    for m in ("seqdt", "gru", "lstm", "transformer", "easp_net"):
        assert m in data["models"]
