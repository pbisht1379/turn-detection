"""Metrics that reflect the real cost function.

Positive class = "turn COMPLETE" (agent should respond).

  False positive -> the agent talks over a user who was mid-thought. Very bad.
  False negative -> the agent waits for the fallback timeout. Merely slow.

So bare accuracy is the wrong headline. We report the operating point that
matters: FPR at a fixed FNR, plus per-slice breakdowns (Hindi, real-audio-only,
and the `endfiller=True` slice where the naive prosody shortcut fails).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             roc_curve)

from .config import HAS_FILLER_COL


def fpr_at_fnr(y: np.ndarray, p: np.ndarray, target_fnr: float = 0.05):
    """Lowest achievable FPR while keeping FNR <= target. Returns (fpr, thr)."""
    if len(np.unique(y)) < 2:
        return float("nan"), 0.5
    fpr, tpr, thr = roc_curve(y, p)
    fnr = 1 - tpr
    ok = fnr <= target_fnr
    if not ok.any():
        return 1.0, float(thr[-1])
    i = int(np.argmin(np.where(ok, fpr, np.inf)))
    return float(fpr[i]), float(thr[i])


def best_threshold(y: np.ndarray, p: np.ndarray, target_fnr: float = 0.05) -> float:
    return fpr_at_fnr(y, p, target_fnr)[1]


def core_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    out: dict[str, float] = {"n": int(len(y))}
    if len(y) == 0:
        return out
    out["acc"] = float((pred == y).mean())
    pos, neg = y == 1, y == 0
    out["fnr"] = float((pred[pos] == 0).mean()) if pos.any() else float("nan")
    out["fpr"] = float((pred[neg] == 1).mean()) if neg.any() else float("nan")
    if len(np.unique(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))
        out["fpr@fnr5"] = fpr_at_fnr(y, p, 0.05)[0]
    return out


def slice_report(df: pd.DataFrame, thr: float = 0.5) -> pd.DataFrame:
    """`df` needs columns: y, p, language, synthetic, endfiller, midfiller.

    `has_filler` is optional; where present, rows whose source corpus never
    annotated fillers are reported as their own slice rather than being counted
    as `endfiller=False`. Without it every row is assumed annotated, matching
    how caches built before that column behaved.
    """
    rows = []

    def add(name: str, mask) -> None:
        sub = df[mask]
        if len(sub) < 10:
            return
        rows.append({"slice": name, **core_metrics(sub.y.values, sub.p.values, thr)})

    def flag(col: str) -> pd.Series:
        return df[col].fillna(False).astype(bool)

    ann = (flag(HAS_FILLER_COL) if HAS_FILLER_COL in df.columns
           else pd.Series(True, index=df.index))
    endf, midf = flag("endfiller"), flag("midfiller")

    t = pd.Series(True, index=df.index)
    add("ALL", t)
    add("real audio only", ~df.synthetic)
    add("synthetic only", df.synthetic)
    # In this dataset endfiller=True implies incomplete BY CONSTRUCTION
    # (P(complete)=0.0 over 72k clips), so the slice is single-class: its
    # "acc" is 1 - FPR, i.e. how often the model avoids interrupting a
    # speaker who paused right after a filler.
    add("endfiller=True (acc = 1-FPR)", endf & ann)
    add("endfiller=False", ~endf & ann)
    add("filler unannotated", ~ann)
    add("midfiller=True", midf & ann)
    for lang in df.language.value_counts().index[:12]:
        add(f"lang={lang}", df.language == lang)
    add("hin & endfiller", (df.language == "hin") & endf & ann)
    add("hin & real", (df.language == "hin") & ~df.synthetic)
    return pd.DataFrame(rows)


def to_markdown(rep: pd.DataFrame) -> str:
    cols = [c for c in ["slice", "n", "acc", "fpr", "fnr", "fpr@fnr5",
                        "roc_auc", "pr_auc"] if c in rep.columns]
    r = rep[cols].copy()
    for c in r.columns:
        if c not in ("slice", "n"):
            r[c] = r[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "-")
    return r.to_markdown(index=False)
