"""Phase 4: Improved Sequence, Attention-Fusion, and EASP-Net v2 Hybrid Architectures."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.models.easp_net import DifferentiableTreeHead
from src.models.seq_backbone import MaskedTemporalAttention, SequenceEventEncoder


def _last_valid_hidden(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lengths = mask.sum(dim=1).clamp(min=1) - 1  # [B]
    idx = lengths.view(-1, 1, 1).expand(-1, 1, h.size(-1))
    return h.gather(dim=1, index=idx).squeeze(1)


class OptGRU(nn.Module):
    """Optimized Causal GRU with Dual Pooling (Attention + Last Valid State) + Tabular Concat."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        tabular_dim: int,
        d_model: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.20,
        max_seq_len: int = 50,
    ) -> None:
        super().__init__()
        self.seq_encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
        self.rnn = nn.GRU(
            d_model, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = MaskedTemporalAttention(hidden_dim)
        self.tab_proj = nn.Sequential(
            nn.Linear(tabular_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.constant_(self.head[-1].bias, -2.29)

    def forward(
        self,
        event_ids: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        mask: torch.Tensor,
        tabular: torch.Tensor,
        prefix_len: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = self.seq_encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.size(1))
        attn_pool, alpha = self.attn(h, mask)
        last_h = _last_valid_hidden(h, mask)
        h_tab = self.tab_proj(tabular)
        logits = self.head(torch.cat([attn_pool, last_h, h_tab], dim=-1)).squeeze(-1)
        return {"logits": logits, "alpha": alpha}


class OptLSTM(nn.Module):
    """Optimized Causal LSTM with Dual Pooling + Tabular Concat."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        tabular_dim: int,
        d_model: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        self.seq_encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
        self.rnn = nn.LSTM(
            d_model, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = MaskedTemporalAttention(hidden_dim)
        self.tab_proj = nn.Sequential(
            nn.Linear(tabular_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.constant_(self.head[-1].bias, -2.29)

    def forward(
        self,
        event_ids: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        mask: torch.Tensor,
        tabular: torch.Tensor,
        prefix_len: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x = self.seq_encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.size(1))
        attn_pool, alpha = self.attn(h, mask)
        last_h = _last_valid_hidden(h, mask)
        h_tab = self.tab_proj(tabular)
        logits = self.head(torch.cat([attn_pool, last_h, h_tab], dim=-1)).squeeze(-1)
        return {"logits": logits, "alpha": alpha}


class LightTransformerFusion(nn.Module):
    """Lightweight Causal Transformer Encoder + Tabular Fusion."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        tabular_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.20,
        max_seq_len: int = 50,
    ) -> None:
        super().__init__()
        self.seq_encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = MaskedTemporalAttention(d_model)
        self.tab_proj = nn.Sequential(
            nn.Linear(tabular_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.constant_(self.head[-1].bias, -2.29)

    def forward(
        self,
        event_ids: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        mask: torch.Tensor,
        tabular: torch.Tensor,
        prefix_len: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, L = event_ids.shape
        x = self.seq_encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats)
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(x + self.pos_emb(pos), mask=causal_mask, src_key_padding_mask=~mask)
        attn_pool, alpha = self.attn(h, mask)
        last_h = _last_valid_hidden(h, mask)
        h_tab = self.tab_proj(tabular)
        logits = self.head(torch.cat([attn_pool, last_h, h_tab], dim=-1)).squeeze(-1)
        return {"logits": logits, "alpha": alpha}


class EASPNetV2(nn.Module):
    """Improved Explainable Adaptive Sequence Prediction Network (EASP-Net v2).

    Architectural upgrades motivated by Phase 9 ablations & Phase 1-3 audits:
    1. Causal GRU sequence encoder + dual pooling (masked attention alpha + last valid hidden state).
    2. Residual Gated Tabular Network preserving linear & nonlinear causal signals.
    3. Prefix-length-conditioned adaptive fusion gate weighting sequential vs tabular streams.
    4. Direct residual linear skip + calibrated low-entropy differentiable tree ensemble head,
       eliminating the gradient bottleneck identified in Phase 9 `ablate_linear_head_no_tree`.
    """

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        tabular_dim: int,
        d_model: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.20,
        max_seq_len: int = 50,
        bottleneck_dim: int = 24,
        num_trees: int = 4,
        tree_depth: int = 3,
        use_tree_head: bool = True,
        tree_residual_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.max_seq_len = int(max_seq_len)
        self.use_tree_head = bool(use_tree_head)
        self.tree_residual_weight = float(tree_residual_weight)

        self.seq_encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
        self.rnn = nn.GRU(
            d_model, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = MaskedTemporalAttention(hidden_dim)
        self.seq_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Residual Tabular Branch
        self.tab_skip = nn.Linear(tabular_dim, d_model)
        self.tab_mlp = nn.Sequential(
            nn.Linear(tabular_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.tab_norm = nn.LayerNorm(d_model)

        # Prefix-aware adaptive gate
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.Sigmoid(),
        )

        # Dual-stream readout: direct linear skip + interpretable bottleneck/tree ensemble
        self.direct_linear = nn.Linear(d_model + tabular_dim, 1)
        nn.init.constant_(self.direct_linear.bias, -2.29)
        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        if use_tree_head:
            self.tree_head = DifferentiableTreeHead(
                in_dim=bottleneck_dim, num_trees=num_trees, depth=tree_depth
            )
        else:
            self.bottleneck_head = nn.Linear(bottleneck_dim, 1)

    def forward(
        self,
        event_ids: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        cont_feats: torch.Tensor,
        mask: torch.Tensor,
        tabular: torch.Tensor,
        prefix_len: torch.Tensor,
        tau: float = 0.35,
    ) -> dict[str, torch.Tensor]:
        x = self.seq_encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.size(1))

        attn_pool, alpha = self.attn(h, mask)
        last_h = _last_valid_hidden(h, mask)
        h_seq = self.seq_proj(torch.cat([attn_pool, last_h], dim=-1))

        h_tab = self.tab_norm(self.tab_skip(tabular) + self.tab_mlp(tabular))

        norm_len = (torch.log1p(prefix_len) / math.log1p(self.max_seq_len)).unsqueeze(-1)
        gate = self.gate_net(torch.cat([h_seq, h_tab, norm_len], dim=-1))
        u = gate * h_seq + (1.0 - gate) * h_tab

        skip_logit = self.direct_linear(torch.cat([u, tabular], dim=-1)).squeeze(-1)
        c = self.bottleneck(u)

        if self.use_tree_head:
            tree_out = self.tree_head(c, tau=tau)
            logits = skip_logit + self.tree_residual_weight * tree_out["logits"]
            return {
                "logits": logits,
                "alpha": alpha,
                "gate": gate,
                "bottleneck": c,
                "leaf_probs": tree_out["leaf_probs"],
                "entropy_loss": tree_out["entropy_loss"],
                "balance_loss": tree_out["balance_loss"],
                "l1_norm": tree_out["l1_norm"],
            }

        logits = skip_logit + 0.5 * self.bottleneck_head(c).squeeze(-1)
        z = torch.zeros((), device=c.device)
        return {
            "logits": logits,
            "alpha": alpha,
            "gate": gate,
            "bottleneck": c,
            "entropy_loss": z,
            "balance_loss": z,
            "l1_norm": z,
        }
