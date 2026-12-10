"""Pooling + classification heads shared by both architectures."""

from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    """Learned attention pooling over time.

    Mean-pooling dilutes the end-of-turn cue across 8 seconds, most of which is
    irrelevant context. Attention pooling lets the model concentrate on the last
    few hundred milliseconds, and the attention weights are directly
    interpretable — we plot them in the demo.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.Tanh(),
            nn.Linear(d_model // 2, 1))

    def forward(self, x: torch.Tensor, return_weights: bool = False):
        # x: (B, T, D)
        a = torch.softmax(self.score(x).squeeze(-1), dim=-1)     # (B, T)
        pooled = torch.einsum("bt,btd->bd", a, x)
        return (pooled, a) if return_weights else pooled


class MultiTaskHead(nn.Module):
    """Primary endpoint head + optional filler auxiliary heads.

    The auxiliary heads are the cheap trick that targets the Hinglish failure
    mode: forcing the encoder to also predict "was there a filler at the end"
    makes it represent filler phonetics explicitly instead of collapsing them
    into a generic falling-pitch = done shortcut.
    """

    def __init__(self, d_model: int, multitask: bool = False, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.endpoint = nn.Linear(d_model, 1)
        self.multitask = multitask
        if multitask:
            self.midfiller = nn.Linear(d_model, 1)
            self.endfiller = nn.Linear(d_model, 1)

    def forward(self, pooled: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.drop(self.norm(pooled))
        out = {"endpoint": self.endpoint(h).squeeze(-1)}
        if self.multitask:
            out["midfiller"] = self.midfiller(h).squeeze(-1)
            out["endfiller"] = self.endfiller(h).squeeze(-1)
        return out
