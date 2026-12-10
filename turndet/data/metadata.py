"""Pull ONLY the non-audio columns from the remote parquet shards.

Parquet is columnar, so selecting 7 small columns downloads a few MB instead of
the 41 GB the audio column would cost. This is what makes Day-0 recon possible
in minutes rather than hours.
"""

from __future__ import annotations

import argparse
import os

import pandas as pd
import pyarrow.parquet as pq

from ..config import HF_TEST_REPO, HF_TRAIN_REPO, META_COLS


def list_shards(repo: str) -> list[str]:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = fs.glob(f"datasets/{repo}/**/*.parquet")
    if not files:
        raise RuntimeError(f"no parquet files found under datasets/{repo}")
    return sorted(files)


def fetch_metadata(repo: str, out_path: str) -> pd.DataFrame:
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    shards = list_shards(repo)
    print(f"{len(shards)} shards in {repo}")

    frames = []
    for i, shard in enumerate(shards):
        with fs.open(shard, "rb") as fh:
            pf = pq.ParquetFile(fh)
            cols = [c for c in META_COLS if c in pf.schema_arrow.names]
            tbl = pf.read(columns=cols)
        df = tbl.to_pandas()
        df["shard"] = shard
        df["row_in_shard"] = range(len(df))
        frames.append(df)
        print(f"  [{i + 1}/{len(shards)}] {os.path.basename(shard)}  {len(df):,} rows")

    meta = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    meta.to_parquet(out_path, index=False)
    print(f"\nwrote {out_path}  ({len(meta):,} rows)")
    return meta


def tri_state(s):
    """Split a possibly-nullable boolean column into (is_true, is_false, missing).

    The parquet columns arrive as object dtype holding real bools and `None`.
    `None` means the source corpus never annotated fillers -- it does NOT mean
    False -- so the three masks are kept distinct and never collapsed.
    """
    missing = s.isna()
    truthy = s.fillna(False).astype(bool)
    return truthy & ~missing, ~truthy & ~missing, missing


def report(meta: pd.DataFrame) -> str:
    """Day-0 recon. Returns a markdown report and prints it."""
    L: list[str] = []
    add = L.append
    n = len(meta)
    add(f"# Dataset recon\n\n**{n:,} rows**\n")

    end_t, end_f, end_na = tri_state(meta["endfiller"])
    mid_t, mid_f, mid_na = tri_state(meta["midfiller"])
    n_ann = int((~end_na).sum())

    add("\n## Label balance\n")
    add(f"- complete (endpoint_bool=True): {meta.endpoint_bool.mean():.1%}")
    add(f"- synthetic: {meta.synthetic.mean():.1%}")
    add(f"- midfiller: {mid_t.sum() / max(1, n_ann):.1%}   "
        f"endfiller: {end_t.sum() / max(1, n_ann):.1%}   "
        f"_(of the {n_ann:,} rows that carry filler annotation)_")

    add("\n## Filler annotation coverage\n")
    add(f"{int(end_na.sum()):,} of {n:,} rows ({end_na.mean():.1%}) have "
        "`midfiller`/`endfiller` = NULL. That is missing annotation, not "
        "`False`: whole source corpora never carried the field. Such rows are "
        "counted as `unannotated` below and never folded into `=False`.\n")
    if end_na.any():
        add("| dataset | unannotated | of which real audio |")
        add("|---|---:|---:|")
        g0 = meta.loc[end_na].groupby("dataset").agg(
            n=("id", "size"), real=("synthetic", lambda c: int((~c).sum()))
        ).sort_values("n", ascending=False)
        for ds, r in g0.iterrows():
            add(f"| {ds} | {int(r.n):,} | {int(r.real):,} |")
        real_na = int((~meta.synthetic & end_na).sum())
        real_tot = int((~meta.synthetic).sum())
        add(f"\n**{real_na:,} of {real_tot:,} real-audio rows "
            f"({real_na / max(1, real_tot):.0%}) are unannotated** -- so every "
            "filler-conditioned slice below describes synthetic audio only.")

    add("\n## The money slice: label rate conditioned on fillers\n")
    add("| slice | n | P(complete) |")
    add("|---|---:|---:|")
    for name, mask in [
        ("all", pd.Series(True, index=meta.index)),
        ("endfiller=True", end_t),
        ("endfiller=False", end_f),
        ("endfiller unannotated", end_na),
        ("midfiller=True", mid_t),
        ("midfiller=False", mid_f),
        ("real audio only", ~meta["synthetic"]),
        ("hin", meta["language"] == "hin"),
        ("hin & endfiller", (meta["language"] == "hin") & end_t),
        ("hin & real", (meta["language"] == "hin") & ~meta["synthetic"]),
    ]:
        sub = meta.loc[mask]
        rate = f"{sub.endpoint_bool.mean():.1%}" if len(sub) else "-"
        add(f"| {name} | {len(sub):,} | {rate} |")

    add("\n## Rows per language\n")
    add("| lang | n | %complete | %synthetic |")
    add("|---|---:|---:|---:|")
    g = meta.groupby("language").agg(
        n=("id", "size"), complete=("endpoint_bool", "mean"),
        synth=("synthetic", "mean")).sort_values("n", ascending=False)
    for lang, r in g.iterrows():
        add(f"| {lang} | {int(r.n):,} | {r.complete:.1%} | {r.synth:.1%} |")

    add("\n## Rows per source dataset\n")
    add("| dataset | n | %complete | %synthetic | langs |")
    add("|---|---:|---:|---:|---:|")
    g2 = meta.groupby("dataset").agg(
        n=("id", "size"), complete=("endpoint_bool", "mean"),
        synth=("synthetic", "mean"), langs=("language", "nunique")
    ).sort_values("n", ascending=False)
    for ds, r in g2.iterrows():
        add(f"| {ds} | {int(r.n):,} | {r.complete:.1%} | {r.synth:.1%} | {int(r.langs)} |")

    add("\n## Sources containing Hindi\n")
    hin = meta[meta.language == "hin"]
    if len(hin):
        g3 = hin.groupby("dataset").agg(
            n=("id", "size"), complete=("endpoint_bool", "mean"),
            synth=("synthetic", "mean"))
        add("| dataset | n | %complete | %synthetic |")
        add("|---|---:|---:|---:|")
        for ds, r in g3.sort_values("n", ascending=False).iterrows():
            add(f"| {ds} | {int(r.n):,} | {r.complete:.1%} | {r.synth:.1%} |")
    else:
        add("_no rows with language == 'hin'_")

    text = "\n".join(L)
    print(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=HF_TRAIN_REPO)
    ap.add_argument("--test-repo", default=HF_TEST_REPO)
    ap.add_argument("--out", default="cache/metadata.parquet")
    ap.add_argument("--test-out", default="cache/metadata_test.parquet")
    ap.add_argument("--report", default="results/data_recon.md")
    ap.add_argument("--skip-test", action="store_true")
    a = ap.parse_args()

    meta = (pd.read_parquet(a.out) if os.path.exists(a.out)
            else fetch_metadata(a.repo, a.out))
    if not a.skip_test and not os.path.exists(a.test_out):
        try:
            fetch_metadata(a.test_repo, a.test_out)
        except Exception as e:  # test repo is optional
            print(f"(could not fetch test metadata: {e})")

    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    with open(a.report, "w", encoding="utf-8") as fh:
        fh.write(report(meta))
    print(f"\nreport -> {a.report}")


if __name__ == "__main__":
    main()
