#!/usr/bin/env python
"""Collect every finished run into one ablation table for the README.

  python scripts/make_table.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd


def pick(slices: list[dict], name: str, key: str = "acc"):
    for s in slices:
        if s.get("slice") == name:
            return s.get(key)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/ablation.md")
    a = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(f"{a.results}/eval_*_{a.split}.json")):
        name = os.path.basename(path)[len("eval_"):-len(f"_{a.split}.json")]
        with open(path) as fh:
            d = json.load(fh)
        head, sl = d["head"], d["slices"]
        cfg_path = f"{a.runs}/{name}/config.json"
        cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
        rows.append({
            "run": name,
            "arch": cfg.get("arch", "-"),
            "acc": head.get("acc"),
            "acc_real": pick(sl, "real audio only"),
            "acc_hin_tts": pick(sl, "lang=hin"),   # all Hindi here is TTS (D5)
            # endfiller=True is single-class incomplete by construction, so
            # the slice "acc" is 1-FPR; report the FPR (interruption rate)
            # directly. Old eval jsons carry the pre-rename slice name.
            "fpr_endfiller": (lambda v: float("nan") if v is None else 1 - v)(
                pick(sl, "endfiller=True (acc = 1-FPR)")
                if pick(sl, "endfiller=True (acc = 1-FPR)") is not None
                else pick(sl, "endfiller=True")),
            "FPR@FNR5": head.get("fpr@fnr5"),
            "PR-AUC": head.get("pr_auc"),
            "thr": d.get("threshold"),
        })

    if not rows:
        raise SystemExit(f"no eval json found in {a.results}/ — run evaluate.py first")
    df = pd.DataFrame(rows).sort_values("run")
    for c in df.columns:
        if c not in ("run", "arch"):
            df[c] = df[c].map(lambda v: f"{v:.4f}" if isinstance(v, float) else "-")

    md = (f"# Ablation — split `{a.split}`\n\n"
          "`fpr_endfiller` = how often the model interrupts a speaker who "
          "paused right after a filler (every endfiller clip is incomplete by "
          "construction). Lower is better; it is the number this project is "
          "really about.\n\n"
          + df.to_markdown(index=False) + "\n")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
