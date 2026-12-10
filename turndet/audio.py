"""Feature front-end.

Two rules this module exists to enforce:

1. **Right-alignment.** The end-of-turn cue lives at the END of the clip. We
   always keep the LAST `MAX_SAMPLES` samples and LEFT-pad anything shorter.
   Getting this backwards silently destroys accuracy, so it lives in exactly
   one place.
2. **Train/inference parity.** The same LogMel module is used by the training
   loop, the evaluator, the ONNX exporter and the Gradio demo.

The mel settings reproduce OpenAI Whisper's front-end (slaney mel scale,
log10 + dynamic-range clamp at 8 decades, scaled to roughly [-1, 1]), so the
pretrained Whisper encoder sees the distribution it was trained on.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torchaudio

from .config import HOP_LENGTH, MAX_SAMPLES, N_FFT, N_FRAMES, N_MELS, SAMPLE_RATE


def right_align(wav: np.ndarray | torch.Tensor, n: int = MAX_SAMPLES):
    """Keep the last `n` samples; left-pad with zeros if shorter."""
    if isinstance(wav, np.ndarray):
        L = wav.shape[-1]
        if L >= n:
            return wav[..., L - n:]
        pad = np.zeros(wav.shape[:-1] + (n - L,), dtype=wav.dtype)
        return np.concatenate([pad, wav], axis=-1)
    L = wav.shape[-1]
    if L >= n:
        return wav[..., L - n:]
    return torch.nn.functional.pad(wav, (n - L, 0))


class LogMel(nn.Module):
    """Whisper-compatible log-mel spectrogram. Input (B, T) float32 in [-1, 1],
    output (B, N_MELS, N_FRAMES). Cheap enough to run on GPU inside the training
    step, which lets us cache raw waveforms and augment at the waveform level."""

    def __init__(self, n_frames: int = N_FRAMES):
        super().__init__()
        self.n_frames = n_frames
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            f_min=0.0,
            f_max=SAMPLE_RATE / 2,
            power=2.0,
            center=True,
            pad_mode="reflect",
            norm="slaney",
            mel_scale="slaney",
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        spec = self.mel(wav)[..., : self.n_frames]           # (B, 80, T)
        if spec.shape[-1] < self.n_frames:                   # pad on the LEFT
            spec = torch.nn.functional.pad(
                spec, (self.n_frames - spec.shape[-1], 0), value=0.0)
        log_spec = torch.clamp(spec, min=1e-10).log10()
        # Whisper's dynamic-range clamp, per-example
        peak = log_spec.amax(dim=(-2, -1), keepdim=True)
        log_spec = torch.maximum(log_spec, peak - 8.0)
        return (log_spec + 4.0) / 4.0


def load_wav(path: str) -> np.ndarray:
    """Read any audio file to mono float32 @ 16 kHz."""
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        t = torch.from_numpy(wav)
        wav = torchaudio.functional.resample(t, sr, SAMPLE_RATE).numpy()
    return wav
