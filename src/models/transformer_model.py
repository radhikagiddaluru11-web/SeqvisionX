"""Phase 7: Causal Transformer Encoder sequence baseline model."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.seq_backbone import MaskedTemporalAttention, SequenceEventEncoder


class TransformerSequenceClassifier(nn.Module):
    """Causal Transformer Encoder + masked temporal attention over clickstream prefixes."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        max_seq_len: int = 50,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = MaskedTemporalAttention(d_model)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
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
        B, L = event_ids.shape
        pos = torch.arange(L, device=event_ids.device).unsqueeze(0).expand(B, L)
        x = self.encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats) + self.pos_emb(pos)

        # Causal upper-triangular mask + key padding mask
        causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        pad_mask = ~mask
        h = self.transformer(x, mask=causal_mask, src_key_padding_mask=pad_mask)
        pooled, alpha = self.attn(h, mask)
        logits = self.head(pooled).squeeze(-1)
        return {"logits": logits, "alpha": alpha}
