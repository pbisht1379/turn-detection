"""Group-aware splits.

A random split leaks: the same source corpus (same speakers, same TTS voice,
same recording chain) lands in both train and val, and the reported number is
fiction.

Recon findings (results/data_recon.md) that shaped this design:
  * there is ZERO real Hindi audio — all 12k hin rows are Chirp3 TTS, so a
    "real Hindi holdout" cannot exist from this dataset alone;
  * all 47.6k real-audio rows are English-family corpora (liva_1,
    midcentury_1, mundo_1, human_5, human_convcollector_1).

So the splits are:

* `test_hin`         — held-out slice of Hindi (synthetic, and we say so).
* `test_real_unseen` — entire real corpora held out (default human_5 +
                       human_convcollector_1): does the model generalise to a
                       recording chain it has never seen? The holdout must not
                       remove all real audio of any language from train; that
                       is asserted below.
* `test`             — general held-out set, stratified by (dataset, language,
                       label).
* `val`              — model selection only.
* `train`            — the rest.

The number this project ultimately cares about — real Hinglish — cannot come
from this dataset; a hand-recorded eval set (scripts/record_eval.py) is the
honest substitute.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


# Two real ENGLISH corpora. mundo_1 is the only real Spanish in the dataset, so
# holding it out would remove all real Spanish from train and the split would
# measure a language shift, not an unseen recording chain. liva_1 is 65% of all
# real audio and must stay trainable. See notebooks/metadata_analysis.ipynb s7.
DEFAULT_REAL_HOLDOUT = "human_5,human_convcollector_1"


def make_splits(index_path: str, out_path: str, seed: int = 1337,
                val_frac: float = 0.06, test_frac: float = 0.08,
                hin_test_frac: float = 0.15,
                holdout_sources: str = DEFAULT_REAL_HOLDOUT) -> pd.DataFrame:
    df = pd.read_parquet(index_path)
    rng = np.random.default_rng(seed)
    df["split"] = "train"

    # 1. entire real corpora -> unseen-recording-chain holdout. liva_1 is 2/3
    #    of all real audio, so it stays trainable; two smaller chains go out.
    srcs = [s for s in holdout_sources.split(",") if s]
    if srcs:
        present = [s for s in srcs if (df.dataset == s).any()]
        df.loc[df.dataset.isin(present), "split"] = "test_real_unseen"
        if present:
            print(f"held out entire sources: {present}")

    pool = df[df.split == "train"]

    # 2. Hindi holdout (synthetic — the dataset has no real Hindi), stratified
    #    by label so both classes are represented
    hin = pool[pool.language == "hin"]
    if len(hin):
        for _, grp in hin.groupby("endpoint_bool"):
            labels = grp.index.to_numpy()
            k = max(1, int(round(len(labels) * hin_test_frac)))
            df.loc[rng.choice(labels, size=min(k, len(labels)), replace=False),
                   "split"] = "test_hin"
        pool = df[df.split == "train"]

    # 3. remaining test/val, stratified by (dataset, language, label)
    def take(frac: float, label: str) -> None:
        nonlocal pool
        if pool.empty:
            return
        pick: list = []
        for pos in pool.groupby(["dataset", "language", "endpoint_bool"],
                                observed=True).indices.values():
            labels = pool.index.to_numpy()[pos]        # positional -> index labels
            k = min(len(labels), max(1, int(round(len(labels) * frac))))
            pick.extend(rng.choice(labels, size=k, replace=False))
        df.loc[pick, "split"] = label
        pool = df[df.split == "train"]

    take(test_frac, "test")
    take(val_frac, "val")

    # Invariants. A split rule that silently selects zero rows, or a holdout
    # that removes a whole (language, real) stratum from train, must fail here
    # and not on evaluation day.
    counts = df.split.value_counts()
    empty = [s for s in ("train", "val", "test", "test_hin", "test_real_unseen")
             if counts.get(s, 0) == 0]
    assert not empty, f"empty split(s): {empty}"
    real_pop = set(df.loc[~df.synthetic, "language"])
    real_tr = set(df.loc[(df.split == "train") & ~df.synthetic, "language"])
    assert real_pop <= real_tr, \
        f"holdout removed all real audio of {sorted(real_pop - real_tr)} from train"

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_parquet(out_path, index=False)

    print(df.split.value_counts().to_string())
    print("\nper-split label rate:")
    print(df.groupby("split").endpoint_bool.mean().to_string())
    print(f"\n-> {out_path}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="cache/train/index.parquet")
    ap.add_argument("--out", default="cache/splits.parquet")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--hin-test-frac", type=float, default=0.15)
    ap.add_argument("--holdout-sources", default=DEFAULT_REAL_HOLDOUT,
                    help="comma list of `dataset` values to hold out entirely "
                         "(pass '' to disable)")
    a = ap.parse_args()
    make_splits(a.index, a.out, a.seed, hin_test_frac=a.hin_test_frac,
                holdout_sources=a.holdout_sources)


if __name__ == "__main__":
    main()
