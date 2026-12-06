"""Phase 15 Consolidated Domain-Invariant Architecture (Behavioural Core + Gated Catalogue Adapter)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.models.easp_net import DifferentiableTreeHead
from src.models.seq_backbone import MaskedTemporalAttention


class SharedBehaviouralSequenceEncoder(nn.Module):
    """Domain-invariant event encoder operating solely on universal event types & continuous cadence.

    Inputs per step:
    - event_ids: 0=<PAD>, 1=view, 2=cart
    - cont_seq_feats: [log1p(inter_event_sec), log1p(prod_cum_freq)]
    Strictly excludes merchant-specific category/brand vocabularies and currency-dependent prices.
    """

    def __init__(self, event_vocab_size: int = 4, d_model: int = 64, dropout: float = 0.20) -> None:
        super().__init__()
        self.emb_event = nn.Embedding(event_vocab_size, 16, padding_idx=0)
        self.cont_proj = nn.Linear(2, 24)
        self.proj = nn.Sequential(
            nn.Linear(16 + 24, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, event_ids: torch.Tensor, cont_seq_feats: torch.Tensor) -> torch.Tensor:
        e = self.emb_event(event_ids)
        c = torch.relu(self.cont_proj(cont_seq_feats))
        return self.proj(torch.cat([e, c], dim=-1))


class CatalogueAdapterModule(nn.Module):
    """Optional gated residual encoder for merchant catalogue metadata.

    When `cat_avail_gate` is 0.0 (catalogue unavailable), residual output is identically 0.0.
    """

    def __init__(self, cat_dim: int, d_model: int = 64, dropout: float = 0.20) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cat_dim + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.gate_scalar = nn.Linear(d_model + 4, d_model)

    def forward(
        self,
        cat_feats: torch.Tensor,
        avail_flags: torch.Tensor,
        h_behav: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cat_in = torch.cat([cat_feats, avail_flags], dim=-1)
        h_cat = self.net(cat_in)
        any_avail = (avail_flags[:, :3].sum(dim=-1, keepdim=True) > 0.0).float()
        g_cat = torch.sigmoid(self.gate_scalar(torch.cat([h_behav, avail_flags], dim=-1))) * any_avail
        return g_cat * h_cat, g_cat


class DomainInvariantEASPNet(nn.Module):
    """Consolidated SeqVisionX Architecture: Shared Behavioural Core + Optional Catalogue Adapter.

    Operates seamlessly with or without merchant-specific catalogue features.
    """

    def __init__(
        self,
        behav_dim: int = 83,
        cat_dim: int = 42,
        d_model: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.20,
        max_seq_len: int = 50,
        bottleneck_dim: int = 24,
        num_trees: int = 4,
        tree_depth: int = 3,
        use_catalogue_adapter: bool = True,
    ) -> None:
        super().__init__()
        self.max_seq_len = int(max_seq_len)
        self.use_catalogue_adapter = bool(use_catalogue_adapter)

        self.seq_encoder = SharedBehaviouralSequenceEncoder(event_vocab_size=4, d_model=d_model, dropout=dropout)
        self.rnn = nn.GRU(d_model, hidden_dim, num_layers=1, batch_first=True)
        self.attn = MaskedTemporalAttention(hidden_dim)
        self.seq_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Canonical 83-feature Behavioural Tabular Branch
        self.tab_skip = nn.Linear(behav_dim, d_model)
        self.tab_mlp = nn.Sequential(
            nn.Linear(behav_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )
        self.tab_norm = nn.LayerNorm(d_model)

        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.Sigmoid(),
        )

        # Optional Gated Catalogue Adapter (produces exactly 0 when catalogue unavailable)
        self.cat_adapter = CatalogueAdapterModule(cat_dim=cat_dim, d_model=d_model, dropout=dropout)

        self.direct_linear = nn.Linear(d_model + behav_dim, 1)
        nn.init.constant_(self.direct_linear.bias, -2.29)
        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
        )
        self.tree_head = DifferentiableTreeHead(in_dim=bottleneck_dim, num_trees=num_trees, depth=tree_depth)

    def forward(
        self,
        event_ids: torch.Tensor,
        cont_seq_feats: torch.Tensor,
        mask: torch.Tensor,
        behav_tabular: torch.Tensor,
        prefix_len: torch.Tensor,
        cat_tabular: torch.Tensor | None = None,
        cat_avail_flags: torch.Tensor | None = None,
        tau: float = 0.35,
    ) -> dict[str, torch.Tensor]:
        x = self.seq_encoder(event_ids, cont_seq_feats)
        lengths = mask.sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out_p, _ = self.rnn(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.size(1))

        attn_pool, alpha = self.attn(h, mask)
        l_idx = (mask.sum(dim=1).clamp(min=1) - 1).view(-1, 1, 1).expand(-1, 1, h.size(-1))
        last_h = h.gather(dim=1, index=l_idx).squeeze(1)
        h_seq = self.seq_proj(torch.cat([attn_pool, last_h], dim=-1))

        h_tab = self.tab_norm(self.tab_skip(behav_tabular) + self.tab_mlp(behav_tabular))
        norm_len = (torch.log1p(prefix_len) / math.log1p(self.max_seq_len)).unsqueeze(-1)
        g_seq = self.fusion_gate(torch.cat([h_seq, h_tab, norm_len], dim=-1))
        u_behav = g_seq * h_seq + (1.0 - g_seq) * h_tab

        if self.use_catalogue_adapter and cat_tabular is not None and cat_avail_flags is not None:
            cat_res, g_cat = self.cat_adapter(cat_tabular, cat_avail_flags, u_behav)
        else:
            cat_res = torch.zeros_like(u_behav)
            g_cat = torch.zeros_like(u_behav)

        u = u_behav + cat_res
        skip_logit = self.direct_linear(torch.cat([u, behav_tabular], dim=-1)).squeeze(-1)
        c = self.bottleneck(u)
        tree_out = self.tree_head(c, tau=tau)
        logits = skip_logit + 0.5 * tree_out["logits"]
        return {
            "logits": logits,
            "alpha": alpha,
            "gate": g_seq,
            "cat_gate": g_cat,
            "entropy_loss": tree_out["entropy_loss"],
        }
