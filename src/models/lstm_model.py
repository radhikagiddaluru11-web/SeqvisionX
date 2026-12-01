"""Phase 7: Causal LSTM sequence baseline model."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.seq_backbone import MaskedTemporalAttention, SequenceEventEncoder


class LSTMSequenceClassifier(nn.Module):
    """Unidirectional LSTM + masked temporal attention over chronological event prefixes."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        d_model: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.attn = MaskedTemporalAttention(hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        event_ids: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        mask: torch.Tensor,
        tabular: torch.Tensor | None = None,
        prefix_len: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        x = self.encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out_packed, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True, total_length=x.size(1))
        pooled, alpha = self.attn(out, mask)
        logits = self.head(pooled).squeeze(-1)
        return {"logits": logits, "alpha": alpha}
