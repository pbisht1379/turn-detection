#!/usr/bin/env python
"""Score every model on the official test repo and write one report.

  python scripts/official_test_report.py                       # all runs/*/best.pt + E0
  python scripts/official_test_report.py --langs eng,hin       # smaller download
  python scripts/official_test_report.py --ckpts runs/E5_final/best.pt --no-baseline

Data: `pipecat-ai/smart-turn-data-v3.2-test`, all 31,527 clips (about 4.8 GB),
cached once into cache/test/. No subset policy, the point is a number that is
comparable to other people's.

Protocol: the threshold for each model is tuned on the TRAINING cache's val
split, never here. Ranking and tuning were done on the internal splits before
this script runs. Every model scored here is appended to
results/test_access.log. Do not pick or tune anything from this report.

Dry run without touching the official data:
  python scripts/official_test_report.py --eval-cache-dir cache/train \\
      --eval-splits-file cache/splits.parquet --split val --ckpts <ckpt> --out <dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from turndet.config import HF_TEST_REPO                                  # noqa: E402
from turndet.metrics import best_threshold, core_metrics, slice_report     # noqa: E402

SPLIT = "official_test"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ensure_cache(meta_path: str, cache_dir: str, langs: tuple[str, ...] | None) -> str:
    if not os.path.exists(meta_path):
        from turndet.data.metadata import fetch_metadata
        fetch_metadata(HF_TEST_REPO, meta_path)
    index = os.path.join(cache_dir, "index.parquet")
    if not os.path.exists(index):
        from turndet.data.build_cache import build
        n_all = len(pd.read_parquet(meta_path))
        build(meta_path, cache_dir, n_all, 0, langs, HF_TEST_REPO)
    splits = os.path.join(cache_dir, "splits.parquet")
    if not os.path.exists(splits):
        pd.read_parquet(index).assign(split=SPLIT).to_parquet(splits, index=False)
    return splits


def log_access(out: str, split: str, what: str) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "test_access.log"), "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now().isoformat(timespec='seconds')}  "
                 f"split={split}  ckpt={what}\n")


def score_checkpoint(ckpt: str, split: str, cache_dir: str, splits_file: str,
                     target_fnr: float, device) -> tuple[pd.DataFrame, float]:
    from evaluate import load_ckpt, predict
    model, cfg = load_ckpt(ckpt, device)
    val = predict(model, cfg, "val", device)                 # training cache
    thr = best_threshold(val.y.values, val.p.values, target_fnr)
    cfg = replace(cfg, cache_dir=cache_dir, splits_file=splits_file)
    df = predict(model, cfg, split, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return df, thr


def score_baseline(split: str, cache_dir: str, splits_file: str,
                   train_cache: str, train_splits: str, limit: int) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from baseline_silence import collect
    Xtr, ytr, _ = collect("train", train_cache, train_splits, limit)
    Xte, yte, meta = collect(split, cache_dir, splits_file)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    return meta.assign(y=yte, p=clf.predict_proba(sc.transform(Xte))[:, 1])


def per_model_rows(name: str, df: pd.DataFrame, thr: float) -> dict:
    y, p = df.y.values.astype(int), df.p.values
    m = core_metrics(y, p, thr)
    lo, hi = wilson(int(((p >= thr).astype(int) == y).sum()), len(y))
    return {"model": name, "thr": thr, "n": len(y), "acc": m["acc"],
            "acc_lo": lo, "acc_hi": hi, "fpr": m["fpr"], "fnr": m["fnr"],
            "fpr@fnr5": m.get("fpr@fnr5"), "roc_auc": m.get("roc_auc"),
            "pr_auc": m.get("pr_auc")}


def slice_value(rep: pd.DataFrame, name: str, col: str):
    r = rep[rep.slice == name]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=None,
                    help="default: every runs/*/best.pt")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--langs", default="", help="comma list to restrict the download")
    ap.add_argument("--meta", default="cache/metadata_test.parquet")
    ap.add_argument("--cache-dir", default="cache/test")
    ap.add_argument("--train-cache", default="cache/train")
    ap.add_argument("--train-splits", default="cache/splits.parquet")
    ap.add_argument("--baseline-limit", type=int, default=40000)
    ap.add_argument("--target-fnr", type=float, default=0.05)
    ap.add_argument("--out", default="results")
    # dry-run overrides: score an internal split instead of the official data
    ap.add_argument("--eval-cache-dir")
    ap.add_argument("--eval-splits-file")
    ap.add_argument("--split", default=SPLIT)
    a = ap.parse_args()

    if a.eval_cache_dir:
        cache_dir, splits_file = a.eval_cache_dir, a.eval_splits_file
    else:
        langs = tuple(x for x in a.langs.split(",") if x) or None
        cache_dir = a.cache_dir
        splits_file = ensure_cache(a.meta, cache_dir, langs)

    ckpts = a.ckpts if a.ckpts is not None else sorted(glob.glob("runs/*/best.pt"))
    if not ckpts and a.no_baseline:
        raise SystemExit("nothing to score: no runs/*/best.pt and --no-baseline")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)

    preds: dict[str, tuple[pd.DataFrame, float]] = {}
    if not a.no_baseline:
        log_access(a.out, a.split, "E0_silence_baseline")
        preds["E0_silence_baseline"] = (
            score_baseline(a.split, cache_dir, splits_file, a.train_cache,
                           a.train_splits, a.baseline_limit), 0.5)
        print("E0 done")
    for ck in ckpts:
        name = os.path.basename(os.path.dirname(ck))
        log_access(a.out, a.split, ck)
        preds[name] = score_checkpoint(ck, a.split, cache_dir, splits_file,
                                       a.target_fnr, device)
        print(f"{name} done  thr={preds[name][1]:.3f}")

    # ---- tables ------------------------------------------------------------
    head, lang_rows, slice_rows, reps = [], [], [], {}
    for name, (df, thr) in preds.items():
        df.to_parquet(f"{a.out}/preds_{name}_{a.split}.parquet", index=False)
        head.append(per_model_rows(name, df, thr))
        rep = slice_report(df, thr)
        reps[name] = rep
        slice_rows.append({
            "model": name,
            "real audio": slice_value(rep, "real audio only", "acc"),
            "synthetic": slice_value(rep, "synthetic only", "acc"),
            "fpr_endfiller": slice_value(rep, "endfiller=True (acc = 1-FPR)", "fpr"),
            "midfiller=True": slice_value(rep, "midfiller=True", "acc"),
            "unannotated": slice_value(rep, "filler unannotated", "acc"),
        })
        for lang in df.language.value_counts().index[:12]:
            sub = df[df.language == lang]
            lang_rows.append({"model": name, "language": lang, "n": len(sub),
                              "acc": core_metrics(sub.y.values, sub.p.values, thr)["acc"]})

    H = pd.DataFrame(head)
    S = pd.DataFrame(slice_rows)
    L = (pd.DataFrame(lang_rows).pivot(index="language", columns="model", values="acc")
         .join(pd.DataFrame(lang_rows).groupby("language").n.first()))
    L = L.sort_values("n", ascending=False)

    any_df = next(iter(preds.values()))[0]
    n_real = int((~any_df.synthetic).sum())
    n_lang = any_df.language.nunique()
    n_ann = int(any_df.has_filler.sum()) if "has_filler" in any_df else 0

    def f4(x):
        return "-" if pd.isna(x) else f"{x:.4f}"

    Hs = H.copy()
    Hs["acc (95% CI)"] = [f"{r.acc:.4f} [{r.acc_lo:.3f}, {r.acc_hi:.3f}]" for r in H.itertuples()]
    Hs = Hs[["model", "thr", "n", "acc (95% CI)", "fpr", "fnr", "fpr@fnr5", "roc_auc", "pr_auc"]]
    for c in ["thr", "fpr", "fnr", "fpr@fnr5", "roc_auc", "pr_auc"]:
        Hs[c] = Hs[c].map(f4)
    Ss = S.copy()
    for c in Ss.columns[1:]:
        Ss[c] = Ss[c].map(f4)
    Ls = L.copy()
    for c in Ls.columns:
        if c != "n":
            Ls[c] = Ls[c].map(f4)

    title = ("official test repo" if a.split == SPLIT
             else f"internal split `{a.split}` (dry run, not the official data)")
    md = [
        f"# All models on the {title}",
        "",
        f"`{HF_TEST_REPO}`" if a.split == SPLIT else "",
        f"{len(any_df):,} clips, {n_lang} languages, {n_real:,} real audio "
        f"({n_real/len(any_df):.1%}), {n_ann:,} with filler annotation.",
        "",
        "Thresholds tuned on the training cache's `val` split at "
        f"FNR<={a.target_fnr:.0%}, applied unchanged. Nothing here was used to "
        "pick or tune a model. Every access is in `test_access.log`.",
        "",
        "## Headline",
        "",
        Hs.to_markdown(index=False),
        "",
        "`fpr` is the rate of interrupting a speaker who was not done. "
        "`fpr@fnr5` is the best FPR reachable on this data at FNR<=5%, "
        "threshold-free.",
        "",
        "## Slices (accuracy, except fpr_endfiller = interruption rate after a filler, lower better)",
        "",
        Ss.to_markdown(index=False),
        "",
        "Filler slices describe synthetic audio only: no real corpus in this "
        "dataset carries filler annotation.",
        "",
        "## Accuracy by language (top 12 by count)",
        "",
        Ls.to_markdown(),
        "",
        "Hindi in this dataset is TTS. Read `hin` as TTS-Hindi.",
        "",
        "## Reference points (published, not re-run here)",
        "",
        "| model | reported | on |",
        "|---|---|---|",
        "| Pipecat Smart Turn v3 (whisper-tiny encoder, 8 M) | 94.3% English, 81-97% per language | this test set |",
        "| neo-lab-smart-turn-english-10h (Whisper-large-v3 + Qwen3.6-27B, linear head) | 82.8% acc, ROC-AUC 0.897 | first 500 English rows of this test set |",
        "",
        "The neo-lab number is on a 500-clip English slice, not the full English "
        "column above; compare direction, not decimals.",
        "",
    ]
    for name, rep in reps.items():
        md += [f"## Full slice report: {name}", "",
               rep.round(4).to_markdown(index=False), ""]

    path = f"{a.out}/official_test_report.md" if a.split == SPLIT \
        else f"{a.out}/report_{a.split}.md"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    H.to_json(path.replace(".md", ".json"), orient="records", indent=2)
    print("\n".join(md[:len(md) - 3 * len(reps)]))
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
