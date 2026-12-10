#!/usr/bin/env python
"""Final evaluation on a held-out split, with threshold tuning and plots.

  python evaluate.py --ckpt runs/E5_multitask/best.pt --split test
  python evaluate.py --ckpt runs/E5_multitask/best.pt --split test_hin

Threshold policy: tuned ONCE on `val` at FNR <= 5%, then applied unchanged to
the test splits. Tuning on test would be cheating and we say so in the output.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from turndet.audio import LogMel
from turndet.config import TrainConfig
from turndet.data.dataset import TurnDataset
from turndet.metrics import (best_threshold, core_metrics, slice_report,
                             to_markdown)
from turndet.modeling.tiny_convgru import build_model


def load_ckpt(path: str, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = TrainConfig(**ck["cfg"])
    cfg.from_scratch = True          # skip the HF download; weights come from ckpt
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, TrainConfig(**ck["cfg"])


@torch.no_grad()
def predict(model, cfg, split: str, device, batch_size: int = 64) -> pd.DataFrame:
    ds = TurnDataset(cfg.cache_dir, cfg.splits_file, split)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    mel_fn = LogMel().to(device)
    ps, ys, idxs = [], [], []
    for b in dl:
        wav = b["wav"].to(device)
        ps.append(torch.sigmoid(model(mel_fn(wav))["endpoint"].float()).cpu())
        ys.append(b["y"])
        idxs.append(b["idx"])
    if not ps:
        return pd.DataFrame()
    idx = torch.cat(idxs).numpy()
    return ds.df.iloc[idx].reset_index(drop=True).assign(
        y=torch.cat(ys).numpy().astype(int), p=torch.cat(ps).numpy())


def plots(df: pd.DataFrame, out_dir: str, tag: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    os.makedirs(out_dir, exist_ok=True)
    if df.y.nunique() < 2:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    fpr, tpr, _ = roc_curve(df.y, df.p)
    ax[0].plot(fpr, tpr, lw=2)
    ax[0].plot([0, 1], [0, 1], "--", lw=1, color="0.7")
    ax[0].set_xlabel("FPR (agent interrupts user)")
    ax[0].set_ylabel("TPR")
    ax[0].set_title(f"ROC — {tag}")
    pr, rc, _ = precision_recall_curve(df.y, df.p)
    ax[1].plot(rc, pr, lw=2)
    ax[1].set_xlabel("recall")
    ax[1].set_ylabel("precision")
    ax[1].set_title(f"PR — {tag}")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/curves_{tag}.png", dpi=140)
    plt.close(fig)

    # threshold sweep: the operating-point picture
    ths = np.linspace(0.02, 0.98, 97)
    fprs = [(df.p[df.y == 0] >= t).mean() for t in ths]
    fnrs = [(df.p[df.y == 1] < t).mean() for t in ths]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ths, fprs, label="FPR — interrupts the user")
    ax.plot(ths, fnrs, label="FNR — agent responds late")
    ax.set_xlabel("threshold on P(complete)")
    ax.set_ylabel("rate")
    ax.set_title(f"Operating point — {tag}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_dir}/threshold_{tag}.png", dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--target-fnr", type=float, default=0.05)
    ap.add_argument("--out", default="results")
    # Score a different cache than the one the checkpoint trained on (the
    # official test repo, D10). The threshold is still tuned on the TRAINING
    # cache's val split, never on the cache being scored.
    ap.add_argument("--eval-cache-dir")
    ap.add_argument("--eval-splits-file")
    a = ap.parse_args()

    # Held-out splits are meant to be touched exactly once, at the very end.
    # Every evaluation against one is appended to an audit log so "the test
    # set was hidden until the final run" is a checkable claim, not a promise.
    if a.split.startswith("test"):
        from datetime import datetime
        os.makedirs(a.out, exist_ok=True)
        with open(f"{a.out}/test_access.log", "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now().isoformat(timespec='seconds')}  "
                     f"split={a.split}  ckpt={a.ckpt}\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_ckpt(a.ckpt, device)

    val = predict(model, cfg, "val", device)
    thr = best_threshold(val.y.values, val.p.values, a.target_fnr) if len(val) else 0.5
    print(f"threshold tuned on VAL at FNR<={a.target_fnr:.0%}: {thr:.3f}")

    if a.eval_cache_dir or a.eval_splits_file:
        from dataclasses import replace
        cfg = replace(cfg, cache_dir=a.eval_cache_dir or cfg.cache_dir,
                      splits_file=a.eval_splits_file or cfg.splits_file)
    df = predict(model, cfg, a.split, device)
    if df.empty:
        raise SystemExit(f"split '{a.split}' is empty")

    rep = slice_report(df, thr)
    head = core_metrics(df.y.values, df.p.values, thr)
    os.makedirs(a.out, exist_ok=True)
    name = os.path.basename(os.path.dirname(a.ckpt))
    md = (f"# {name} — split `{a.split}`\n\n"
          f"Threshold **{thr:.3f}** (tuned on val at FNR<={a.target_fnr:.0%}, "
          f"not on this split).\n\n"
          f"**{head.get('acc', float('nan')):.4f} accuracy** · "
          f"FPR {head.get('fpr', float('nan')):.4f} · "
          f"FNR {head.get('fnr', float('nan')):.4f} · "
          f"PR-AUC {head.get('pr_auc', float('nan')):.4f}\n\n"
          + to_markdown(rep) + "\n")
    path = f"{a.out}/eval_{name}_{a.split}.md"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    df.to_parquet(f"{a.out}/preds_{name}_{a.split}.parquet", index=False)
    plots(df, f"{a.out}/figures", f"{name}_{a.split}")
    print(md)
    print(f"-> {path}")
    with open(f"{a.out}/eval_{name}_{a.split}.json", "w", encoding="utf-8") as fh:
        json.dump({"threshold": thr, "head": head,
                   "slices": rep.to_dict("records")}, fh, indent=2)


if __name__ == "__main__":
    main()
