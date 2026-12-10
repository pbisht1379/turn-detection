"""Model B — genuinely from-scratch tiny classifier on log-mel.

No pretrained weights. Depthwise-separable convs downsample time by 8x, a small
bi-GRU models the temporal contour, attention pooling reads out. ~0.4 M params,
roughly 20x smaller than the Whisper encoder.

The point of this model is the trade-off curve: if it lands within a few points
of Model A at 1/20th the size, that is a more interesting result for a
"tiny + fast" brief than Model A alone.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import N_FRAMES, N_MELS
from .heads import AttentionPool, MultiTaskHead


class SepConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 2, k: int = 5):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, stride=stride, padding=k // 2, groups=cin)
        self.pw = nn.Conv1d(cin, cout, 1)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class TinyConvGRU(nn.Module):
    def __init__(self, multitask: bool = False, width: int = 96,
                 n_mels: int = N_MELS, dropout: float = 0.1, **_):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv1d(n_mels, w, 5, stride=2, padding=2),
            nn.BatchNorm1d(w), nn.GELU())
        self.blocks = nn.Sequential(
            SepConvBlock(w, w, stride=2),
            SepConvBlock(w, w, stride=2),
            SepConvBlock(w, w, stride=1))
        self.gru = nn.GRU(w, w // 2, num_layers=1, batch_first=True,
                          bidirectional=True)
        self.pool = AttentionPool(w)
        self.head = MultiTaskHead(w, multitask=multitask, dropout=dropout)

    def encoder_parameters(self):
        return list(self.stem.parameters()) + list(self.blocks.parameters()) \
            + list(self.gru.parameters())

    def head_parameters(self):
        return list(self.pool.parameters()) + list(self.head.parameters())

    def forward(self, mel: torch.Tensor, return_attn: bool = False):
        x = self.blocks(self.stem(mel))          # (B, W, T/8)
        x, _ = self.gru(x.transpose(1, 2))       # (B, T/8, W)
        if return_attn:
            pooled, attn = self.pool(x, return_weights=True)
            out = self.head(pooled)
            out["attn"] = attn
            return out
        return self.head(self.pool(x))


def build_model(cfg):
    if cfg.arch == "whisper":
        from .whisper_head import WhisperTurnModel
        return WhisperTurnModel(pretrained=cfg.pretrained,
                                from_scratch=cfg.from_scratch,
                                multitask=cfg.multitask,
                                freeze_encoder=cfg.freeze_encoder,
                                n_frames=N_FRAMES)
    if cfg.arch == "convgru":
        return TinyConvGRU(multitask=cfg.multitask,
                           width=getattr(cfg, "width", 128))
    raise ValueError(f"unknown arch {cfg.arch}")
