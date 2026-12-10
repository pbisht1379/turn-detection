#!/usr/bin/env python
"""E0 — the baseline you must beat, and the one most projects forget.

A logistic regression on hand-crafted, essentially free features:
trailing-silence duration, energy slope at the end, clip duration, and the
final-window energy. If the neural model does not clearly beat this, it has
learned "how long was the pause" and nothing about prosody — which is exactly
the failure a fixed VAD timeout already gives you for free.

  python scripts/baseline_silence.py
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

# running this by path puts scripts/ on sys.path, not the repo root, so the
# `turndet` package next to it is invisible without this
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from turndet.config import SAMPLE_RATE                              # noqa: E402
from turndet.data.dataset import TurnDataset                        # noqa: E402
from turndet.metrics import core_metrics, slice_report, to_markdown  # noqa: E402


def features(wav: np.ndarray) -> np.ndarray:
    """(B, T) float32 -> (B, F) simple energy/duration features."""
    frame, hop = 400, 160
    x = torch.from_numpy(wav) if isinstance(wav, np.ndarray) else wav
    frames = x.unfold(-1, frame, hop)                       # (B, n, frame)
    rms = frames.pow(2).mean(-1).sqrt()                     # (B, n)
    peak = rms.amax(-1, keepdim=True).clamp(min=1e-8)
    norm = rms / peak
    speech = norm > 0.10

    B, n = speech.shape
    idx = torch.arange(n).expand(B, n)
    last = torch.where(speech, idx, torch.full_like(idx, -1)).amax(-1)
    trail_sil = (n - 1 - last).float() * hop / SAMPLE_RATE  # seconds of trailing silence
    first = torch.where(speech, idx, torch.full_like(idx, n)).amin(-1)
    dur = ((last - first).clamp(min=0).float() * hop / SAMPLE_RATE)

    tail = norm[:, -50:]
    t = torch.arange(tail.shape[-1], dtype=torch.float32)
    t = (t - t.mean()) / (t.std() + 1e-8)
    slope = (tail * t).mean(-1)                             # energy trend at the end

    return torch.stack([
        trail_sil, dur, speech.float().mean(-1), norm[:, -20:].mean(-1),
        slope, rms.mean(-1) / peak.squeeze(-1), norm[:, -100:-50].mean(-1),
    ], dim=-1).numpy()


def collect(split: str, cache_dir: str, splits_file: str, limit: int = 0):
    ds = TurnDataset(cache_dir, splits_file, split, max_samples=limit)
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4)
    X, y, idx = [], [], []
    for b in dl:
        X.append(features(b["wav"]))
        y.append(b["y"].numpy())
        idx.append(b["idx"].numpy())
    if not X:
        return np.zeros((0, 7)), np.zeros(0), ds.df.iloc[:0]
    idx = np.concatenate(idx)
    return (np.concatenate(X), np.concatenate(y).astype(int),
            ds.df.iloc[idx].reset_index(drop=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache/train")
    ap.add_argument("--splits", default="cache/splits.parquet")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=40000)
    ap.add_argument("--out", default="results/eval_E0_silence_baseline.md")
    a = ap.parse_args()

    if a.split.startswith("test"):          # same audit trail as evaluate.py
        from datetime import datetime
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(os.path.join(os.path.dirname(a.out) or ".", "test_access.log"),
                  "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')}  "
                     f"split={a.split}  ckpt=E0_silence_baseline\n")

    Xtr, ytr, _ = collect("train", a.cache_dir, a.splits, a.limit)
    Xte, yte, meta = collect(a.split, a.cache_dir, a.splits)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))[:, 1]

    df = meta.assign(y=yte, p=p)
    m = core_metrics(yte, p, 0.5)
    md = (f"# E0 — silence/energy logistic-regression baseline (`{a.split}`)\n\n"
          f"Trained on {len(ytr):,} clips, 7 hand-crafted features.\n\n"
          f"**acc {m.get('acc', float('nan')):.4f}** · "
          f"PR-AUC {m.get('pr_auc', float('nan')):.4f} · "
          f"FPR@FNR5 {m.get('fpr@fnr5', float('nan')):.4f}\n\n"
          f"Feature weights: " +
          ", ".join(f"{n}={w:+.2f}" for n, w in zip(
              ["trail_silence", "speech_dur", "speech_frac", "tail_energy",
               "tail_slope", "mean_energy", "pre_tail_energy"], clf.coef_[0]))
          + "\n\n" + to_markdown(slice_report(df, 0.5)) + "\n")
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
