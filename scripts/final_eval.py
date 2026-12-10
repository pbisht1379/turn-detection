#!/usr/bin/env python
"""D10: the one run on the official test repo.

  python scripts/final_eval.py --ckpt runs/E5_final/best.pt

1. Builds a waveform cache of the ENTIRE official `smart-turn-data-v3.2-test`
   repo (31,527 clips, ~4.8 GB download) into cache/test/, if not present.
   No subset selection: the point is a number comparable to everyone else's.
2. Writes cache/test/splits.parquet with every row in split "official_test".
3. Runs evaluate.py on it. The threshold comes from the TRAINING cache's val
   split (evaluate.py does that itself); this cache is only ever scored.
   The run is appended to results/test_access.log like any other test split.

Use --langs to restrict the download (e.g. --langs eng,hin) if 4.8 GB is too
much; the report then says so in its title.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from turndet.config import HF_TEST_REPO  # noqa: E402

SPLIT = "official_test"


def build_cache(meta_path: str, cache_dir: str, langs: tuple[str, ...] | None) -> None:
    from turndet.data.build_cache import build
    meta = pd.read_parquet(meta_path)
    target = len(meta)                       # everything; no subset policy here
    build(meta_path, cache_dir, target, seed=0, keep_langs=langs, repo=HF_TEST_REPO)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", default="cache/metadata_test.parquet")
    ap.add_argument("--cache-dir", default="cache/test")
    ap.add_argument("--langs", default="", help="comma list; empty = all")
    ap.add_argument("--target-fnr", type=float, default=0.05)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    langs = tuple(x for x in a.langs.split(",") if x) or None

    if not os.path.exists(a.meta):
        from turndet.data.metadata import fetch_metadata
        fetch_metadata(HF_TEST_REPO, a.meta)

    index = os.path.join(a.cache_dir, "index.parquet")
    if not os.path.exists(index):
        build_cache(a.meta, a.cache_dir, langs)

    splits = os.path.join(a.cache_dir, "splits.parquet")
    idx = pd.read_parquet(index)
    idx.assign(split=SPLIT).to_parquet(splits, index=False)
    print(f"{len(idx):,} clips in split '{SPLIT}'")

    cmd = [sys.executable, "evaluate.py", "--ckpt", a.ckpt, "--split", SPLIT,
           "--eval-cache-dir", a.cache_dir, "--eval-splits-file", splits,
           "--target-fnr", str(a.target_fnr), "--out", a.out]
    print(" ".join(cmd))
    raise SystemExit(subprocess.run(cmd, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
