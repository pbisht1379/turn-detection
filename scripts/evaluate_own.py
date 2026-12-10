#!/usr/bin/env python
"""Score the hand-recorded Hinglish eval set (see record_eval.py).

  python scripts/evaluate_own.py --ckpt runs/E5_multitask/best.pt
  python scripts/evaluate_own.py --ckpt artifacts/turn_detector_int8.onnx --threshold 0.62
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from turndet.audio import load_wav  # noqa: E402
from turndet.inference import TurnDetector  # noqa: E402
from turndet.metrics import core_metrics  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dir", default="eval_hinglish")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="results/eval_own_hinglish.md")
    a = ap.parse_args()

    labels_path = os.path.join(a.dir, "labels.csv")
    if not os.path.exists(labels_path):
        raise SystemExit(f"{labels_path} not found — run scripts/record_eval.py first")

    det = TurnDetector(a.ckpt, threshold=a.threshold)
    rows = []
    with open(labels_path, newline="", encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            path = os.path.join(a.dir, r["file"])
            if not os.path.exists(path):
                continue
            p = det(load_wav(path))["p_complete"]
            rows.append(dict(file=r["file"], y=int(r["label"]),
                             cat=r["category"], text=r["text"], p=p))

    y = np.array([r["y"] for r in rows])
    p = np.array([r["p"] for r in rows])
    m = core_metrics(y, p, a.threshold)

    L = [f"# Hand-recorded Hinglish eval — `{os.path.basename(a.ckpt)}`",
         f"\n{len(rows)} clips, threshold {a.threshold:.2f}",
         f"\n**acc {m.get('acc', 0):.3f}** · FPR {m.get('fpr', 0):.3f} · "
         f"FNR {m.get('fnr', 0):.3f} · ROC-AUC {m.get('roc_auc', float('nan')):.3f}",
         "\n## By category\n", "| category | n | acc | mean P(complete) |",
         "|---|---:|---:|---:|"]
    cats = sorted({r["cat"] for r in rows})
    for c in cats:
        sub = [r for r in rows if r["cat"] == c]
        yy = np.array([r["y"] for r in sub])
        pp = np.array([r["p"] for r in sub])
        acc = ((pp >= a.threshold).astype(int) == yy).mean()
        L.append(f"| {c} | {len(sub)} | {acc:.2f} | {pp.mean():.3f} |")
    L.append("\n## Every clip\n")
    L.append("| ok | y | p | category | text |")
    L.append("|---|---|---:|---|---|")
    for r in sorted(rows, key=lambda r: abs(r["y"] - r["p"]), reverse=True):
        pred = int(r["p"] >= a.threshold)
        mark = "✅" if pred == r["y"] else "❌"
        L.append(f"| {mark} | {r['y']} | {r['p']:.3f} | {r['cat']} | {r['text']} |")

    md = "\n".join(L) + "\n"
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf8") as fh:
        fh.write(md)
    print(md)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
