"""Shared PyTorch event embedding encoder, masked temporal attention, and dataset loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class SequenceEventEncoder(nn.Module):
    """Shared multi-modal clickstream event embedding layer (no duplicated embedding code)."""

    def __init__(
        self,
        vocab_sizes: dict[str, int],
        d_model: int = 64,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.emb_event = nn.Embedding(vocab_sizes["event_type"], 8, padding_idx=0)
        self.emb_cat1 = nn.Embedding(vocab_sizes["category_l1"], 12, padding_idx=0)
        self.emb_cat2 = nn.Embedding(vocab_sizes["category_l2"], 16, padding_idx=0)
        self.emb_brand = nn.Embedding(vocab_sizes["brand"], 16, padding_idx=0)
        # 4 continuous per-step signals: log1p(price), is_zero_price, log1p(dt), log1p(prod_cum_freq)
        self.num_proj = nn.Linear(4, 12)
        in_dim = 8 + 12 + 16 + 16 + 12  # 64
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        event_ids: torch.Tensor,
        cat1_ids: torch.Tensor,
        cat2_ids: torch.Tensor,
        brand_ids: torch.Tensor,
        cont_feats: torch.Tensor,
    ) -> torch.Tensor:
        e = self.emb_event(event_ids)
        c1 = self.emb_cat1(cat1_ids)
        c2 = self.emb_cat2(cat2_ids)
        b = self.emb_brand(brand_ids)
        num = torch.relu(self.num_proj(cont_feats))
        x = torch.cat([e, c1, c2, b, num], dim=-1)
        return self.proj(x)


class MaskedTemporalAttention(nn.Module):
    """Interpretable masked additive attention pooling over causal sequence states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, L, D], mask: [B, L] bool (True = valid event)
        scores = self.attn(h).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.softmax(scores, dim=-1)  # [B, L]
        pooled = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)  # [B, D]
        return pooled, alpha


class PrefixSequenceDataset(Dataset):
    """Memory-efficient pre-padded tensor dataset for PyTorch CPU training."""

    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors
        self.n = len(tensors["target"])

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        return (
            self.tensors["event_ids"][idx],
            self.tensors["cat1_ids"][idx],
            self.tensors["cat2_ids"][idx],
            self.tensors["brand_ids"][idx],
            self.tensors["cont_feats"][idx],
            self.tensors["mask"][idx],
            self.tensors["tabular"][idx],
            self.tensors["prefix_len"][idx],
            self.tensors["target"][idx],
        )


def load_sequence_split_tensors(
    prefixes_parquet: Path,
    scaled_features_parquet: Path,
    feature_cols: list[str],
    max_seq_len: int = 50,
) -> tuple[dict[str, torch.Tensor], pd.DataFrame]:
    """Load pre-padded sequence tensors + scaled tabular vector aligned 1-to-1."""
    pdf = pd.read_parquet(
        prefixes_parquet,
        columns=[
            "session_id", "user_id", "target", "completion_ratio", "prefix_len",
            "seq_event_ids", "seq_cat_l1_ids", "seq_cat_l2_ids", "seq_brand_ids",
            "seq_prices", "seq_is_zero_price", "seq_inter_event_sec", "seq_prod_cum_freq",
        ],
    )
    fdf = pd.read_parquet(scaled_features_parquet, columns=feature_cols)
    assert len(pdf) == len(fdf)

    n = len(pdf)
    ev_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    c1_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    c2_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    br_arr = np.zeros((n, max_seq_len), dtype=np.int64)
    cont_arr = np.zeros((n, max_seq_len, 4), dtype=np.float32)
    mask_arr = np.zeros((n, max_seq_len), dtype=bool)

    seqs_ev = pdf["seq_event_ids"].tolist()
    seqs_c1 = pdf["seq_cat_l1_ids"].tolist()
    seqs_c2 = pdf["seq_cat_l2_ids"].tolist()
    seqs_br = pdf["seq_brand_ids"].tolist()
    seqs_pr = pdf["seq_prices"].tolist()
    seqs_zf = pdf["seq_is_zero_price"].tolist()
    seqs_dt = pdf["seq_inter_event_sec"].tolist()
    seqs_pf = pdf["seq_prod_cum_freq"].tolist()

    for i in range(n):
        L = min(len(seqs_ev[i]), max_seq_len)
        ev_arr[i, :L] = seqs_ev[i][-L:]
        c1_arr[i, :L] = seqs_c1[i][-L:]
        c2_arr[i, :L] = seqs_c2[i][-L:]
        br_arr[i, :L] = seqs_br[i][-L:]
        mask_arr[i, :L] = True
        cont_arr[i, :L, 0] = np.log1p(np.maximum(0.0, seqs_pr[i][-L:]))
        cont_arr[i, :L, 1] = seqs_zf[i][-L:]
        cont_arr[i, :L, 2] = np.log1p(np.maximum(0.0, seqs_dt[i][-L:]))
        cont_arr[i, :L, 3] = np.log1p(np.maximum(0.0, seqs_pf[i][-L:]))

    tensors = {
        "event_ids": torch.from_numpy(ev_arr),
        "cat1_ids": torch.from_numpy(c1_arr),
        "cat2_ids": torch.from_numpy(c2_arr),
        "brand_ids": torch.from_numpy(br_arr),
        "cont_feats": torch.from_numpy(cont_arr),
        "mask": torch.from_numpy(mask_arr),
        "tabular": torch.from_numpy(np.array(fdf.to_numpy(dtype=np.float32), copy=True)),
        "prefix_len": torch.from_numpy(np.array(pdf["prefix_len"].to_numpy(dtype=np.float32), copy=True)),
        "target": torch.from_numpy(np.array(pdf["target"].to_numpy(dtype=np.float32), copy=True)),
    }
    meta = pdf[["session_id", "user_id", "target", "completion_ratio", "prefix_len"]].copy()
    return tensors, meta
