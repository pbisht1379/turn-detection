"""Model A — Whisper-tiny encoder + attention-pool + (multi-task) linear head.

The one trick that matters for latency
--------------------------------------
Whisper's encoder is hard-wired to 30 s of audio (3000 mel frames -> 1500
positions). Feeding it our 8 s clip means padding 22 s of silence: a 3.75x
waste of compute for zero information. We therefore truncate the (sinusoidal,
non-learned) positional embedding table to the first 400 rows, which is exactly
8 s. Same weights, same behaviour on the region we care about, ~4x faster.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ENCODER_POSITIONS, N_FRAMES, N_MELS
from .heads import AttentionPool, MultiTaskHead

TINY = dict(d_model=384, encoder_layers=4, encoder_attention_heads=6)


def _build_encoder(pretrained: str, from_scratch: bool, n_positions: int):
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    if from_scratch:
        cfg = WhisperConfig(num_mel_bins=N_MELS, decoder_layers=1,
                            decoder_attention_heads=TINY["encoder_attention_heads"],
                            max_source_positions=n_positions, **TINY)
        return WhisperEncoder(cfg)

    from transformers import WhisperModel

    enc = WhisperModel.from_pretrained(pretrained).encoder
    # --- truncate positional embeddings from 30 s to 8 s ---------------------
    old = enc.embed_positions
    new = nn.Embedding(n_positions, old.embedding_dim)
    new.weight.data.copy_(old.weight.data[:n_positions])
    new.weight.requires_grad_(False)          # Whisper's are fixed sinusoids
    enc.embed_positions = new
    enc.config.max_source_positions = n_positions
    if hasattr(enc, "max_source_positions"):
        enc.max_source_positions = n_positions
    return enc


class WhisperTurnModel(nn.Module):
    def __init__(self, pretrained: str = "openai/whisper-tiny",
                 from_scratch: bool = False, multitask: bool = False,
                 freeze_encoder: bool = False, n_frames: int = N_FRAMES,
                 dropout: float = 0.1):
        super().__init__()
        self.n_frames = n_frames
        n_pos = n_frames // 2
        self.encoder = _build_encoder(pretrained, from_scratch, n_pos)
        d = self.encoder.config.d_model
        self.pool = AttentionPool(d)
        self.head = MultiTaskHead(d, multitask=multitask, dropout=dropout)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def encoder_parameters(self):
        return self.encoder.parameters()

    def head_parameters(self):
        return list(self.pool.parameters()) + list(self.head.parameters())

    def forward(self, mel: torch.Tensor, return_attn: bool = False):
        # mel: (B, N_MELS, N_FRAMES)
        h = self.encoder(mel).last_hidden_state             # (B, T/2, D)
        if return_attn:
            pooled, attn = self.pool(h, return_weights=True)
            out = self.head(pooled)
            out["attn"] = attn
            return out
        return self.head(self.pool(h))
