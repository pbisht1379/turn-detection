#!/usr/bin/env python
"""End-to-end smoke test on synthetic audio — no network, no dataset needed.

Builds a fake cache of procedurally generated clips whose label is genuinely
recoverable from the audio (complete turns end with a falling-pitch vowel and
clean silence; incomplete turns end with a sustained flat "filler" tone), then
runs: cache -> splits -> dataset -> both models -> train loop -> eval -> ONNX.

If this passes, the wiring is sound and the only thing left is real data.

  python scripts/smoke_test.py
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from turndet.audio import LogMel, right_align                      # noqa: E402
from turndet.config import MAX_SAMPLES, N_FRAMES, N_MELS, SAMPLE_RATE, TrainConfig  # noqa: E402
from turndet.data.dataset import TurnDataset, indic_sampler        # noqa: E402
from turndet.metrics import core_metrics, slice_report, to_markdown  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache_smoke")
LANGS = ["hin", "eng", "mar", "spa"]
SOURCES = ["fake_a", "fake_b", "fake_c"]
UNANNOTATED_SOURCE = "fake_c"          # this corpus has no filler labels


def synth_clip(rng, complete: bool, endfiller: bool):
    """Speech-like: a few voiced 'syllables', then either a falling final vowel
    + silence (complete) or a sustained flat filler (incomplete)."""
    sr = SAMPLE_RATE
    parts = []
    for _ in range(rng.integers(2, 6)):
        d = rng.uniform(0.12, 0.30)
        t = np.arange(int(d * sr)) / sr
        f0 = rng.uniform(110, 220)
        sig = sum((1.0 / h) * np.sin(2 * np.pi * f0 * h * t) for h in (1, 2, 3))
        env = np.hanning(len(t))
        parts.append(sig * env)
        parts.append(np.zeros(int(rng.uniform(0.02, 0.08) * sr)))
    if complete:
        d = rng.uniform(0.15, 0.30)
        t = np.arange(int(d * sr)) / sr
        f0 = np.linspace(rng.uniform(180, 230), rng.uniform(90, 120), len(t))
        tail = np.sin(2 * np.pi * np.cumsum(f0) / sr) * np.linspace(1, 0.15, len(t))
    else:
        d = rng.uniform(0.35, 0.7) if endfiller else rng.uniform(0.15, 0.3)
        t = np.arange(int(d * sr)) / sr
        f0 = rng.uniform(130, 170)
        tail = np.sin(2 * np.pi * f0 * t) * (0.9 if endfiller else 0.6)
    parts.append(tail)
    parts.append(np.zeros(int(rng.uniform(0.1, 0.5) * sr)))
    w = np.concatenate(parts).astype(np.float32)
    w += rng.normal(0, 0.01, len(w)).astype(np.float32)
    w = w / (np.abs(w).max() + 1e-8) * 0.9
    return w[-MAX_SAMPLES:]


def build_fake_cache(n: int = 900, seed: int = 0):
    rng = np.random.default_rng(seed)
    os.makedirs(CACHE, exist_ok=True)
    rows, offset = [], 0
    with open(f"{CACHE}/wavs.i16", "wb") as fh:
        for i in range(n):
            complete = bool(rng.random() < 0.5)
            endfiller = bool((not complete) and rng.random() < 0.5)
            w = synth_clip(rng, complete, endfiller)
            pcm = np.clip(w * 32767, -32768, 32767).astype(np.int16)
            fh.write(pcm.tobytes())
            src = str(rng.choice(SOURCES))
            # mirror the real dataset: one whole corpus carries no filler
            # annotation at all, so its rows must be masked out of the aux loss
            # rather than counted as "not a filler"
            has_filler = src != UNANNOTATED_SOURCE
            rows.append(dict(
                id=f"s{i:06d}", language=str(rng.choice(LANGS)),
                endpoint_bool=complete,
                midfiller=bool(rng.random() < 0.2) if has_filler else False,
                endfiller=endfiller if has_filler else False,
                has_filler=has_filler, synthetic=bool(rng.random() < 0.6),
                dataset=src, offset=offset,
                n_samples=len(pcm), duration=len(pcm) / SAMPLE_RATE))
            offset += len(pcm)
    df = pd.DataFrame(rows)
    df.to_parquet(f"{CACHE}/index.parquet", index=False)
    return df


def _colour_ok() -> bool:
    if os.name != "nt":
        return sys.stdout.isatty()
    try:  # enable ANSI on Windows 10+ consoles
        import ctypes
        k = ctypes.windll.kernel32
        return bool(k.SetConsoleMode(k.GetStdHandle(-11), 7))
    except Exception:
        return False


_GREEN, _RESET = ("\033[32m", "\033[0m") if _colour_ok() else ("", "")


def ok(msg: str) -> None:
    print(f"  {_GREEN}PASS{_RESET} {msg}")


def wipe_cache(*datasets) -> None:
    """Delete the smoke cache, for real.

    Windows will not unlink a file that still has an open mapping, and both the
    waveform memmap and onnxruntime's model mapping live inside CACHE. Closing
    them explicitly (plus a gc pass for any temporary TurnDetector) is what
    makes the delete actually happen, instead of silently leaving a 40 MB blob
    behind the way a bare `ignore_errors=True` did.
    """
    for d in datasets:
        try:
            d.close()
        except Exception:
            pass
    gc.collect()
    for _ in range(3):
        shutil.rmtree(CACHE, ignore_errors=True)
        if not os.path.exists(CACHE):
            return
        gc.collect()
    print(f"  WARN could not remove {CACHE} (still held open); delete it manually")


def main() -> None:
    wipe_cache()
    print("1. building synthetic cache")
    df = build_fake_cache()
    n_unann = int((~df.has_filler).sum())
    assert 0 < n_unann < len(df), n_unann
    ok(f"{len(df)} clips, {os.path.getsize(f'{CACHE}/wavs.i16')/1e6:.1f} MB, "
       f"{n_unann} without filler annotation")

    print("2. splits")
    from turndet.data.splits import make_splits
    # hold out fake_b (NOT fake_c: that is the unannotated source, and check 3
    # needs unannotated rows to remain in train to exercise filler_mask)
    sp = make_splits(f"{CACHE}/index.parquet", f"{CACHE}/splits.parquet",
                     seed=0, val_frac=0.15, test_frac=0.15,
                     holdout_sources="fake_b")
    assert set(sp.split) >= {"train", "val", "test", "test_hin",
                             "test_real_unseen"}, set(sp.split)
    assert sp[sp.split == "train"].dataset.eq("fake_b").sum() == 0
    assert (sp[sp.split == "test_hin"].language == "hin").all()
    ok("splits: test_hin + unseen-source holdout, no leakage into train")

    print("3. dataset + right-alignment")
    ds = TurnDataset(CACHE, f"{CACHE}/splits.parquet", "train")
    b = ds[0]
    assert b["wav"].shape == (MAX_SAMPLES,), b["wav"].shape
    assert "filler_mask" in b
    fm = np.array([ds[i]["filler_mask"].item() for i in range(len(ds))])
    assert set(np.unique(fm)) <= {0.0, 1.0} and 0.0 in fm and 1.0 in fm
    unann = ds.df.dataset.to_numpy() == UNANNOTATED_SOURCE
    assert np.array_equal(fm == 0.0, unann), "filler_mask must track has_filler"
    short = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    aligned = right_align(short, 6)
    assert np.allclose(aligned, [0, 0, 0, 1, 2, 3]), aligned
    ok("waveform (128000,), right-aligned with LEFT padding")
    ok(f"filler_mask zeroes exactly the {int(unann.sum())} unannotated rows")

    print("4. augmentation")
    da = TurnDataset(CACHE, f"{CACHE}/splits.parquet", "train", augment=True)
    for i in range(8):
        assert da[i]["wav"].shape == (MAX_SAMPLES,)
    ok("speed/telephony/reverb/noise keep the shape")

    print("5. log-mel")
    mel = LogMel()(torch.stack([ds[i]["wav"] for i in range(4)]))
    assert mel.shape == (4, N_MELS, N_FRAMES), mel.shape
    assert torch.isfinite(mel).all()
    ok(f"mel {tuple(mel.shape)}  range [{mel.min():.2f}, {mel.max():.2f}]")

    print("6. sampler")
    s = indic_sampler(ds, 4.0)
    assert len(list(iter(s))) == len(ds)
    ok("indic-weighted sampler")

    print("7. models")
    from turndet.modeling.tiny_convgru import build_model
    results = {}
    for arch, extra in [("whisper", dict(from_scratch=True)), ("convgru", {})]:
        cfg = TrainConfig(arch=arch, multitask=True, **extra)
        m = build_model(cfg)
        out = m(mel, return_attn=True)
        n = sum(p.numel() for p in m.parameters())
        assert out["endpoint"].shape == (4,)
        assert {"midfiller", "endfiller"} <= set(out)
        assert out["attn"].shape[0] == 4
        assert abs(float(out["attn"][0].sum().detach()) - 1.0) < 1e-4
        results[arch] = n
        ok(f"{arch}: {n/1e6:.2f}M params, attn sums to 1")

    print("8. short training run (conv-GRU, CPU)")
    cfg = TrainConfig(name="smoke", arch="convgru", multitask=True,
                      cache_dir=CACHE, splits_file=f"{CACHE}/splits.parquet",
                      epochs=3, batch_size=16, num_workers=0, amp_dtype="off",
                      lr=3e-3, encoder_lr=3e-3, out_dir=f"{CACHE}/runs",
                      indic_oversample=2.0, wandb_project="")
    import json
    os.makedirs(f"{CACHE}/runs", exist_ok=True)
    with open(f"{CACHE}/smoke.json", "w") as fh:
        json.dump({k: v for k, v in cfg.__dict__.items()}, fh)
    import yaml
    with open(f"{CACHE}/smoke.yaml", "w") as fh:
        yaml.safe_dump(cfg.__dict__, fh)
    r = subprocess.run([sys.executable, "train.py", "--config", f"{CACHE}/smoke.yaml"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        raise SystemExit("train.py failed")
    tail = [l for l in r.stdout.splitlines() if l.startswith("[val]")]
    print("   " + "\n   ".join(tail))
    accs = [float(l.split("acc=")[1].split()[0]) for l in tail if "acc=" in l]
    assert os.path.exists(f"{CACHE}/runs/smoke/best.pt")
    assert max(accs) > 0.60, f"model did not learn the synthetic task: {accs}"
    ok(f"train.py ran, best val acc {max(accs):.3f} on a learnable synthetic task")

    print("9. evaluate.py")
    r = subprocess.run([sys.executable, "evaluate.py", "--ckpt",
                        f"{CACHE}/runs/smoke/best.pt", "--split", "test",
                        "--out", f"{CACHE}/results"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("evaluate.py failed")
    ok("evaluate.py produced slice report + curves")

    print("10. metrics sanity")
    y = np.array([1, 1, 0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.4, 0.6])
    m = core_metrics(y, p, 0.5)
    assert abs(m["acc"] - 4 / 6) < 1e-9, m
    assert abs(m["fnr"] - 1 / 3) < 1e-9 and abs(m["fpr"] - 1 / 3) < 1e-9, m
    ok("accuracy/FPR/FNR match hand-computed values")

    sr = slice_report(ds.df.assign(y=ds.df.endpoint_bool.astype(int),
                                   p=np.linspace(0, 1, len(ds.df))))
    sl = set(sr.slice)
    assert "filler unannotated" in sl, sl
    n_ef = int(sr.loc[sr.slice == "endfiller=False", "n"].iloc[0])
    assert n_ef == int((~ds.df.endfiller.astype(bool) & ds.df.has_filler).sum())
    ok("slice_report keeps unannotated rows out of endfiller=False")

    print("11. ONNX export + int8 + latency")
    r = subprocess.run([sys.executable, "export_onnx.py", "--ckpt",
                        f"{CACHE}/runs/smoke/best.pt", "--out", f"{CACHE}/artifacts"],
                       cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("export_onnx.py failed")
    print("   " + "\n   ".join(r.stdout.strip().splitlines()[-6:]))
    ok("ONNX exported and benchmarked")

    print("12. inference wrapper parity (torch vs onnx)")
    from turndet.inference import TurnDetector
    wav = ds[0]["wav"].numpy()
    dt = TurnDetector(f"{CACHE}/runs/smoke/best.pt")
    pt = dt(wav)["p_complete"]
    onnx_path = f"{CACHE}/artifacts/turn_detector_fp32.onnx"
    do = None
    if os.path.exists(onnx_path):
        do = TurnDetector(onnx_path)
        po = do(wav)["p_complete"]
        assert abs(pt - po) < 1e-3, (pt, po)
        ok(f"torch {pt:.4f} == onnx {po:.4f}")
    # resampling path
    import torchaudio
    w8 = torchaudio.functional.resample(torch.from_numpy(wav), 16000, 8000).numpy()
    _ = dt(w8, sample_rate=8000)
    ok("8 kHz input resampled and scored")

    print(f"\n{_GREEN}ALL CHECKS PASSED{_RESET}")
    print(f"whisper-tiny encoder head: {results['whisper']/1e6:.2f}M params")
    print(f"tiny conv-GRU:             {results['convgru']/1e6:.2f}M params")
    del dt, do
    wipe_cache(ds, da)
    assert not os.path.exists(CACHE), CACHE
    ok("smoke cache removed")


if __name__ == "__main__":
    main()

