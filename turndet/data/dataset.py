"""Torch Dataset over the flat int16 waveform cache."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler, get_worker_info

from ..augment import WaveAugment
from ..audio import right_align
from ..config import HAS_FILLER_COL, INDIC_LANGS, MAX_SAMPLES


class TurnDataset(Dataset):
    def __init__(self, cache_dir: str, splits_file: str, split: str,
                 augment: bool = False, seed: int = 0, max_samples: int = 0):
        self.wav_path = f"{cache_dir}/wavs.i16"
        df = pd.read_parquet(splits_file)
        # `split` may be a comma list, e.g. "train,test,test_hin" for the
        # final model (D10). Held-out splits are merged only there, explicitly.
        wanted = [s for s in split.split(",") if s]
        df = df[df.split.isin(wanted)].reset_index(drop=True)
        if max_samples and len(df) > max_samples:
            df = df.sample(max_samples, random_state=seed).reset_index(drop=True)
        self.df = df
        # 1.0 where the source corpus actually annotated midfiller/endfiller.
        # Caches built before this column existed are treated as fully
        # annotated, which is what they implicitly assumed.
        self.filler_mask = (df[HAS_FILLER_COL].to_numpy().astype(np.float32)
                            if HAS_FILLER_COL in df.columns
                            else np.ones(len(df), dtype=np.float32))
        self.aug = WaveAugment(seed=seed) if augment else None
        self._aug_seed = seed
        self._aug_seeded = False
        self._mm: np.memmap | None = None

    def __len__(self) -> int:
        return len(self.df)

    def _mem(self) -> np.memmap:
        # opened lazily so each dataloader worker gets its own handle
        if self._mm is None:
            self._mm = np.memmap(self.wav_path, dtype=np.int16, mode="r")
        return self._mm

    def _augment(self, w: torch.Tensor) -> torch.Tensor:
        # Every worker starts from an identical copy of self.aug, so without a
        # per-worker offset all N of them draw the SAME sequence of speed/SNR/
        # gain values and real augmentation diversity collapses to 1/N. Seeded
        # lazily, like the memmap above, because the worker id only exists once
        # we are actually inside the worker.
        if not self._aug_seeded:
            info = get_worker_info()
            self.aug.rng = np.random.default_rng(
                self._aug_seed + (info.id + 1 if info is not None else 0))
            self._aug_seeded = True
        return self.aug(w)

    def close(self) -> None:
        """Release the memmap handle.

        Windows refuses to delete a file while any mapping of it is open, so
        anything that cleans up a cache directory (the smoke test) must call
        this first. Safe to call more than once; the handle reopens lazily.
        """
        mm, self._mm = self._mm, None
        if mm is not None:
            mm._mmap.close()

    def __getstate__(self):
        # Windows/macOS DataLoader workers use spawn, which pickles the dataset.
        # A live memmap is not picklable, so drop it and let each worker reopen.
        state = self.__dict__.copy()
        state["_mm"] = None
        state["_aug_seeded"] = False
        return state

    def __getitem__(self, i: int):
        r = self.df.iloc[i]
        pcm = self._mem()[int(r.offset): int(r.offset) + int(r.n_samples)]
        w = torch.from_numpy(np.asarray(pcm, dtype=np.float32) / 32768.0)
        if self.aug is not None:
            w = self._augment(w)
        w = right_align(w, MAX_SAMPLES)
        return {
            "wav": w,
            "y": torch.tensor(float(r.endpoint_bool)),
            "midfiller": torch.tensor(float(r.midfiller)),
            "endfiller": torch.tensor(float(r.endfiller)),
            "filler_mask": torch.tensor(float(self.filler_mask[i])),
            "idx": i,
        }


def indic_sampler(ds: TurnDataset, factor: float, seed: int = 0):
    """WeightedRandomSampler that up-weights Indic languages by `factor` and
    also rebalances the two classes to 50/50."""
    df = ds.df
    w = np.ones(len(df), dtype=np.float64)
    w[df.language.isin(INDIC_LANGS).to_numpy()] *= factor
    pos = df.endpoint_bool.to_numpy().astype(bool)
    if pos.any() and (~pos).any():
        w[pos] *= 0.5 / pos.mean()
        w[~pos] *= 0.5 / (~pos).mean()
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w), num_samples=len(df),
                                 replacement=True, generator=g)
