"""Select a subset, download only the audio for that subset, and write a
compact on-disk cache.

Cache layout (in `--cache-dir`):
  wavs.i16      flat int16 PCM @ 16 kHz, all clips concatenated
  index.parquet one row per clip: metadata + byte offset/length into wavs.i16

Why raw waveforms and not mels: waveform-level augmentation (speed perturb,
telephony band, reverb) is the highest-value augmentation for this task, and a
4060 computes log-mels for a batch in well under a millisecond. Variable-length
storage keeps the cache to roughly half what fixed 8 s padding would cost.
"""

from __future__ import annotations

import argparse
import io
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..config import HF_TRAIN_REPO, INDIC_LANGS, MAX_SAMPLES, SAMPLE_RATE


def select_subset(meta: pd.DataFrame, target: int, seed: int = 0,
                  keep_langs: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Priority order:
       1. every Indic-language row (our target domain)
       2. every real (non-synthetic) row
       3. a class-balanced, source-stratified sample of the rest
    """
    rng = np.random.default_rng(seed)
    if keep_langs:
        meta = meta[meta.language.isin(keep_langs)]

    must_mask = meta.language.isin(INDIC_LANGS) | (~meta.synthetic)
    must, rest = meta[must_mask], meta[~must_mask]
    room = max(0, target - len(must))

    if room and len(rest):
        if room >= len(rest):
            picked = rest
        else:
            # proportional allocation across (dataset, language, label) groups so
            # no single source or class dominates the filler rows
            frac = room / len(rest)
            groups = rest.groupby(["dataset", "language", "endpoint_bool"],
                                  observed=True).indices  # positional indices
            take = []
            for pos in groups.values():
                k = min(len(pos), max(1, int(round(len(pos) * frac))))
                take.append(rng.choice(pos, size=k, replace=False))
            sel = np.concatenate(take) if take else np.array([], dtype=int)
            if len(sel) > room:
                sel = rng.choice(sel, size=room, replace=False)
            picked = rest.iloc[sel]
        sub = pd.concat([must, picked])
    else:
        sub = must

    sub = sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"subset: {len(sub):,} rows "
          f"(indic+real core {len(must):,}, target {target:,})")
    return sub


def build(meta_path: str, cache_dir: str, target: int, seed: int,
          keep_langs: tuple[str, ...] | None, repo: str) -> None:
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    os.makedirs(cache_dir, exist_ok=True)
    meta = pd.read_parquet(meta_path)
    sub = select_subset(meta, target, seed, keep_langs)

    fs = HfFileSystem()
    wav_path = os.path.join(cache_dir, "wavs.i16")
    rows: list[dict] = []
    offset = 0
    n_fail = 0

    with open(wav_path, "wb") as out:
        # group by shard so each remote file is opened exactly once
        for shard, part in sub.groupby("shard", sort=False):
            want = set(part.row_in_shard.tolist())
            by_row = part.set_index("row_in_shard")
            print(f"{os.path.basename(shard)}: {len(want):,} clips")
            with fs.open(shard, "rb") as fh:
                pf = pq.ParquetFile(fh)
                base = 0
                for rg in range(pf.num_row_groups):
                    n_rg = pf.metadata.row_group(rg).num_rows
                    hits = [r for r in range(base, base + n_rg) if r in want]
                    if not hits:
                        base += n_rg
                        continue
                    tbl = pf.read_row_group(rg, columns=["audio"])
                    audio = tbl.column("audio").to_pylist()
                    for r in hits:
                        rec = audio[r - base]
                        try:
                            raw = rec["bytes"] if isinstance(rec, dict) else rec
                            wav, sr = sf.read(io.BytesIO(raw), dtype="float32",
                                              always_2d=True)
                            wav = wav.mean(axis=1)
                            if sr != SAMPLE_RATE:
                                import torch
                                import torchaudio
                                wav = torchaudio.functional.resample(
                                    torch.from_numpy(wav), sr, SAMPLE_RATE).numpy()
                            wav = wav[-MAX_SAMPLES:]                # right-align
                            pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
                        except Exception:
                            n_fail += 1
                            continue
                        out.write(pcm.tobytes())
                        m = by_row.loc[r]
                        # NULL filler fields mean "this corpus never annotated
                        # fillers", not False. Record that explicitly so the aux
                        # loss can skip these rows instead of learning "not a
                        # filler" from a label that was never assigned.
                        has_f = bool(pd.notna(m.midfiller) and pd.notna(m.endfiller))
                        rows.append(dict(
                            id=m.id, language=m.language,
                            endpoint_bool=bool(m.endpoint_bool),
                            midfiller=bool(m.midfiller) if has_f else False,
                            endfiller=bool(m.endfiller) if has_f else False,
                            has_filler=has_f,
                            synthetic=bool(m.synthetic), dataset=m.dataset,
                            offset=offset, n_samples=len(pcm),
                            duration=len(pcm) / SAMPLE_RATE))
                        offset += len(pcm)
                    base += n_rg

    idx = pd.DataFrame(rows)
    idx.to_parquet(os.path.join(cache_dir, "index.parquet"), index=False)
    gb = offset * 2 / 1e9
    print(f"\ncached {len(idx):,} clips ({n_fail} decode failures), {gb:.2f} GB")
    print(f"mean duration {idx.duration.mean():.2f}s  ->  {cache_dir}/")
    n_unann = int((~idx.has_filler).sum()) if len(idx) else 0
    print(f"filler annotation: {len(idx) - n_unann:,} labelled, "
          f"{n_unann:,} unannotated (excluded from the aux loss)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="cache/metadata.parquet")
    ap.add_argument("--cache-dir", default="cache/train")
    ap.add_argument("--repo", default=HF_TRAIN_REPO)
    ap.add_argument("--target", type=int, default=120_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--langs", default="", help="comma list to restrict languages")
    a = ap.parse_args()
    langs = tuple(x for x in a.langs.split(",") if x) or None
    build(a.meta, a.cache_dir, a.target, a.seed, langs, a.repo)


if __name__ == "__main__":
    main()
