"""Waveform + spectrogram augmentation, dependency-free (torch/torchaudio only).

Chosen for this specific problem:

* speed perturbation  — changes speaking rate without changing the completion cue
* telephony band      — Indian voice agents mostly run over 8 kHz phone lines;
                        training only on studio-band audio is a domain gap
* room reverb         — synthetic exponentially-decaying RIR
* additive noise / gain
* SpecAugment         — time/freq masking, applied on GPU after the mel

Deliberately NOT included: time-reversal, pitch shift beyond speed perturb, or
random cropping from the LEFT edge — all three can destroy or move the
end-of-turn cue, which is the one thing the label depends on.
"""

from __future__ import annotations

import numpy as np
import torch
import torchaudio

from .config import MAX_SAMPLES, SAMPLE_RATE


class WaveAugment:
    def __init__(self, p_speed=0.5, p_tel=0.3, p_reverb=0.25, p_noise=0.4,
                 p_gain=0.5, seed: int = 0):
        self.p = dict(speed=p_speed, tel=p_tel, reverb=p_reverb,
                      noise=p_noise, gain=p_gain)
        self.rng = np.random.default_rng(seed)

    def _speed(self, w: torch.Tensor) -> torch.Tensor:
        rate = float(self.rng.choice([0.9, 0.95, 1.05, 1.1]))
        new_sr = int(SAMPLE_RATE * rate)
        return torchaudio.functional.resample(w, SAMPLE_RATE, new_sr)

    def _telephony(self, w: torch.Tensor) -> torch.Tensor:
        w = torchaudio.functional.resample(w, SAMPLE_RATE, 8000)
        if self.rng.random() < 0.5:                      # mu-law codec artefacts
            w = torchaudio.functional.mu_law_decoding(
                torchaudio.functional.mu_law_encoding(w.clamp(-1, 1), 256), 256)
        return torchaudio.functional.resample(w, 8000, SAMPLE_RATE)

    def _reverb(self, w: torch.Tensor) -> torch.Tensor:
        rt60 = float(self.rng.uniform(0.1, 0.5))
        n = int(rt60 * SAMPLE_RATE)
        t = torch.arange(n, dtype=torch.float32)
        rir = torch.randn(n) * torch.exp(-6.9 * t / max(n, 1))
        rir[0] = 1.0
        rir = rir / rir.norm()
        # FFT convolution, not direct. The RIR runs to 8000 taps against a
        # 128000-sample clip -- a direct conv1d is ~1e9 MACs on one dataloader
        # thread (~6 s per clip), which starves the GPU completely.
        #
        # Padded to a power of two rather than handed to fftconvolve: the
        # natural full length (128000 + n - 1) lands on sizes with large prime
        # factors, and the mixed-radix FFT is ~7x slower there than on 2^18.
        # Same full linear convolution either way, truncated the same way.
        m = 1 << (w.shape[-1] + n - 2).bit_length()
        out = torch.fft.irfft(torch.fft.rfft(w, m) * torch.fft.rfft(rir, m), m)
        return out[: w.shape[-1]]

    def __call__(self, w: torch.Tensor) -> torch.Tensor:
        if self.rng.random() < self.p["speed"]:
            w = self._speed(w)
        if self.rng.random() < self.p["tel"]:
            w = self._telephony(w)
        if self.rng.random() < self.p["reverb"]:
            w = self._reverb(w)
        if self.rng.random() < self.p["noise"]:
            snr = float(self.rng.uniform(10, 35))
            rms = w.pow(2).mean().sqrt().clamp(min=1e-8)
            w = w + torch.randn_like(w) * rms * (10 ** (-snr / 20))
        if self.rng.random() < self.p["gain"]:
            w = w * float(self.rng.uniform(0.5, 1.5))
        peak = w.abs().max()
        if peak > 1.0:
            w = w / peak
        # keep the right edge — the label lives there
        return w[-MAX_SAMPLES:]


def spec_augment(mel: torch.Tensor, n_time=2, w_time=40, n_freq=2, w_freq=8):
    """In-place-safe SpecAugment on (B, n_mels, T)."""
    B, F, T = mel.shape
    mel = mel.clone()
    for _ in range(n_time):
        t = torch.randint(0, w_time + 1, (B,), device=mel.device)
        t0 = (torch.rand(B, device=mel.device) * (T - t).clamp(min=1)).long()
        ar = torch.arange(T, device=mel.device)[None, :]
        m = (ar >= t0[:, None]) & (ar < (t0 + t)[:, None])
        mel = mel.masked_fill(m[:, None, :], 0.0)
    for _ in range(n_freq):
        f = torch.randint(0, w_freq + 1, (B,), device=mel.device)
        f0 = (torch.rand(B, device=mel.device) * (F - f).clamp(min=1)).long()
        ar = torch.arange(F, device=mel.device)[None, :]
        m = (ar >= f0[:, None]) & (ar < (f0 + f)[:, None])
        mel = mel.masked_fill(m[:, :, None], 0.0)
    return mel
