"""Phase 7B: EASP-Net — Explainable Adaptive Sequence Prediction Network.

Proposed hybrid research architecture combining:
1. Causal GRU (or causal Transformer) sequence encoder + masked temporal attention pooling (alpha_t).
2. Prefix-safe behavioural tabular residual MLP branch.
3. Prefix-length-conditioned adaptive fusion gate g(h_seq, h_tab, log(1+k)).
4. Shallow, low-entropy differentiable decision tree ensemble head over a compact bottleneck.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.seq_backbone import MaskedTemporalAttention, SequenceEventEncoder


class DifferentiableTreeHead(nn.Module):
    """Ensemble of M shallow differentiable binary decision trees of depth D."""

    def __init__(
        self,
        in_dim: int,
        num_trees: int = 4,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.num_trees = int(num_trees)
        self.depth = int(depth)
        self.num_internal = (2**self.depth) - 1
        self.num_leaves = 2**self.depth

        # Node routing parameters: [M, num_internal, in_dim]
        self.node_weights = nn.Parameter(torch.randn(self.num_trees, self.num_internal, in_dim) * 0.1)
        self.node_bias = nn.Parameter(torch.zeros(self.num_trees, self.num_internal))
        # Leaf log-odds contributions: [M, num_leaves]
        self.leaf_logits = nn.Parameter(torch.zeros(self.num_trees, self.num_leaves))

        # Precompute binary routing path indicators: path_dir[leaf, level] in {0(left), 1(right)}
        # and ancestor node index at each level
        anc_idx = torch.zeros(self.num_leaves, self.depth, dtype=torch.long)
        is_left = torch.zeros(self.num_leaves, self.depth, dtype=torch.float32)
        for leaf in range(self.num_leaves):
            node = 0
            for lvl in range(self.depth):
                bit = (leaf >> (self.depth - 1 - lvl)) & 1  # 0=left, 1=right
                anc_idx[leaf, lvl] = node
                is_left[leaf, lvl] = 1.0 - float(bit)
                node = 2 * node + 1 + bit
        self.register_buffer("anc_idx", anc_idx)
        self.register_buffer("is_left", is_left)

        # Depth weights 2^(-d) for tree balance regularizer (Frosst & Hinton)
        depth_w = torch.tensor([2.0 ** (-int(math.floor(math.log2(n + 1)))) for n in range(self.num_internal)])
        self.register_buffer("depth_weights", depth_w)

    def forward(self, c: torch.Tensor, tau: float = 0.5) -> dict[str, torch.Tensor]:
        # c: [B, in_dim]
        # Compute internal node left-branch probabilities: p_left [B, M, num_internal]
        raw = torch.einsum("bd,mnd->bmn", c, self.node_weights) + self.node_bias.unsqueeze(0)
        p_left = torch.sigmoid(raw / max(tau, 1e-3))  # [B, M, num_internal]
        p_right = 1.0 - p_left

        # Gather path probabilities across depth levels: [B, M, num_leaves, depth]
        p_l_anc = p_left[:, :, self.anc_idx]
        p_r_anc = p_right[:, :, self.anc_idx]
        is_l = self.is_left.view(1, 1, self.num_leaves, self.depth)
        step_probs = is_l * p_l_anc + (1.0 - is_l) * p_r_anc
        leaf_probs = torch.prod(step_probs, dim=-1)  # [B, M, num_leaves]

        # Normalize numerically (exact sum is already ~1.0)
        leaf_probs = leaf_probs / (leaf_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # Ensemble prediction logit
        tree_logits = (leaf_probs * self.leaf_logits.unsqueeze(0)).sum(dim=-1)  # [B, M]
        logits = tree_logits.mean(dim=-1)  # [B]

        # Path entropy regularizer (encourages sharp single-path confidence)
        entropy = -(leaf_probs * torch.log(leaf_probs + 1e-9)).sum(dim=-1).mean()

        # Split balance regularizer (prevents dead leaves)
        mean_route = p_left.mean(dim=0)  # [M, num_internal]
        bal_loss = (
            self.depth_weights.unsqueeze(0)
            * (-0.5 * torch.log(mean_route + 1e-6) - 0.5 * torch.log(1.0 - mean_route + 1e-6))
        ).mean()

        l1_norm = self.node_weights.abs().mean()
        return {
            "logits": logits,
            "leaf_probs": leaf_probs,
            "entropy_loss": entropy,
            "balance_loss": bal_loss,
            "l1_norm": l1_norm,
        }


class EASPNet(nn.Module):
    """Explainable Adaptive Sequence Prediction Network."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        tabular_dim: int,
        d_model: int = 64,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
        max_seq_len: int = 50,
        bottleneck_dim: int = 16,
        num_trees: int = 4,
        tree_depth: int = 3,
        backbone_type: str = "gru",
        use_seq_branch: bool = True,
        use_tab_branch: bool = True,
        use_adaptive_gate: bool = True,
        use_tree_head: bool = True,
    ) -> None:
        super().__init__()
        self.max_seq_len = int(max_seq_len)
        self.backbone_type = backbone_type
        self.use_seq_branch = use_seq_branch
        self.use_tab_branch = use_tab_branch
        self.use_adaptive_gate = use_adaptive_gate
        self.use_tree_head = use_tree_head

        if use_seq_branch:
            self.seq_encoder = SequenceEventEncoder(vocab_sizes, d_model=d_model, dropout=dropout)
            if backbone_type == "gru":
                self.rnn = nn.GRU(
                    d_model, hidden_dim, num_layers=num_layers, batch_first=True,
                    dropout=dropout if num_layers > 1 else 0.0,
                )
            elif backbone_type == "transformer":
                self.pos_emb = nn.Embedding(max_seq_len, d_model)
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                    dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
                )
                self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
            else:
                raise ValueError(f"Unknown backbone_type: {backbone_type}")
            self.attn = MaskedTemporalAttention(hidden_dim)
            self.seq_proj = nn.Sequential(nn.Linear(hidden_dim, d_model), nn.LayerNorm(d_model))

        if use_tab_branch:
            self.tab_mlp = nn.Sequential(
                nn.Linear(tabular_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        if use_seq_branch and use_tab_branch:
            if use_adaptive_gate:
                self.gate_net = nn.Sequential(
                    nn.Linear(d_model * 2 + 1, d_model),
                    nn.Sigmoid(),
                )
            else:
                self.concat_proj = nn.Sequential(
                    nn.Linear(d_model * 2, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                )

        self.bottleneck = nn.Sequential(
            nn.Linear(d_model, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.Tanh(),
        )
        if use_tree_head:
            self.tree_head = DifferentiableTreeHead(
                in_dim=bottleneck_dim, num_trees=num_trees, depth=tree_depth
            )
        else:
            self.linear_head = nn.Linear(bottleneck_dim, 1)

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
        tau: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        alpha = None
        gate = None

        if self.use_seq_branch:
            x = self.seq_encoder(event_ids, cat1_ids, cat2_ids, brand_ids, cont_feats)
            if self.backbone_type == "gru":
                lengths = mask.sum(dim=1).clamp(min=1).cpu()
                packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
                out_p, _ = self.rnn(packed)
                h, _ = nn.utils.rnn.pad_packed_sequence(out_p, batch_first=True, total_length=x.size(1))
            else:
                B, L = event_ids.shape
                pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
                causal_mask = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
                h = self.transformer(x + self.pos_emb(pos), mask=causal_mask, src_key_padding_mask=~mask)
            h_seq_raw, alpha = self.attn(h, mask)
            h_seq = self.seq_proj(h_seq_raw)

        if self.use_tab_branch:
            h_tab = self.tab_mlp(tabular)

        if self.use_seq_branch and self.use_tab_branch:
            if self.use_adaptive_gate:
                norm_len = (torch.log1p(prefix_len) / math.log1p(self.max_seq_len)).unsqueeze(-1)
                gate = self.gate_net(torch.cat([h_seq, h_tab, norm_len], dim=-1))
                u = gate * h_seq + (1.0 - gate) * h_tab
            else:
                u = self.concat_proj(torch.cat([h_seq, h_tab], dim=-1))
        elif self.use_seq_branch:
            u = h_seq
        else:
            u = h_tab

        c = self.bottleneck(u)

        if self.use_tree_head:
            tree_out = self.tree_head(c, tau=tau)
            out: dict[str, torch.Tensor] = {
                "logits": tree_out["logits"],
                "leaf_probs": tree_out["leaf_probs"],
                "entropy_loss": tree_out["entropy_loss"],
                "balance_loss": tree_out["balance_loss"],
                "l1_norm": tree_out["l1_norm"],
                "bottleneck": c,
            }
        else:
            z = torch.zeros((), device=c.device)
            out = {
                "logits": self.linear_head(c).squeeze(-1),
                "entropy_loss": z,
                "balance_loss": z,
                "l1_norm": z,
                "bottleneck": c,
            }

        if alpha is not None:
            out["alpha"] = alpha
        if gate is not None:
            out["gate"] = gate
        return out


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Imbalance-aware weighted focal BCE loss."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    focal_factor = (1.0 - pt).pow(gamma)
    weights = torch.where(targets > 0.5, pos_weight, 1.0)
    return (weights * focal_factor * bce).mean()
