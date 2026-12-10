#!/usr/bin/env python
"""Training entry point.

  python train.py --config configs/E2_whisper_finetune.yaml
  python train.py --config configs/E5_multitask.yaml --epochs 8

Everything about an experiment lives in the yaml so the ablation table is
reproducible from the repo alone.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, fields

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from turndet.audio import LogMel
from turndet.augment import spec_augment
from turndet.config import TrainConfig
from turndet.data.dataset import TurnDataset, indic_sampler
from turndet.metrics import core_metrics, slice_report, to_markdown
from turndet.modeling.tiny_convgru import build_model


def load_config(path: str | None, overrides: dict) -> TrainConfig:
    data: dict = {}
    if path:
        import yaml
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
    valid = {f.name for f in fields(TrainConfig)}
    bad = set(data) - valid
    if bad:
        raise SystemExit(f"unknown config keys: {sorted(bad)}")
    data.update({k: v for k, v in overrides.items() if v is not None})
    return TrainConfig(**data)


def set_seed(s: int) -> None:
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, mel_fn, loader, device, amp_dtype, meta: pd.DataFrame):
    model.eval()
    ps, ys, idxs = [], [], []
    for b in loader:
        wav = b["wav"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(mel_fn(wav))["endpoint"]
        ps.append(torch.sigmoid(logits.float()).cpu())
        ys.append(b["y"])
        idxs.append(b["idx"])
    p = torch.cat(ps).numpy()
    y = torch.cat(ys).numpy().astype(int)
    idx = torch.cat(idxs).numpy()
    df = meta.iloc[idx].reset_index(drop=True).assign(y=y, p=p)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    _TYPES = {"bool": bool, "int": int, "float": float, "str": str}
    for f in fields(TrainConfig):
        t = f.type if not isinstance(f.type, str) else _TYPES.get(f.type, str)
        flag = f"--{f.name.replace('_', '-')}"
        if t is bool:
            ap.add_argument(flag, dest=f.name, action="store_true", default=None)
            ap.add_argument(f"--no-{f.name.replace('_', '-')}", dest=f.name,
                            action="store_false", default=None)
        else:
            ap.add_argument(flag, dest=f.name, type=t, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, {k: v for k, v in vars(a).items() if k != "config"})

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                 "off": None}[cfg.amp_dtype]
    if device.type == "cpu":
        amp_dtype = None
        # falling back silently costs days; a CPU-only wheel on a CUDA machine
        # is the usual cause and is invisible except for this line
        print(f"!! CUDA unavailable -- training on CPU (torch {torch.__version__}).")
        print("   The full ladder is days rather than hours this way. If this box")
        print("   has an NVIDIA GPU you are on the CPU-only wheel; see the CUDA")
        print("   install line in README.md > Quick start.", flush=True)

    out_dir = os.path.join(cfg.out_dir, cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(asdict(cfg), fh, indent=2)

    # ---- data ---------------------------------------------------------------
    assert "val" not in cfg.train_splits.split(",") and \
        "test_real_unseen" not in cfg.train_splits.split(","), cfg.train_splits
    tr = TurnDataset(cfg.cache_dir, cfg.splits_file, cfg.train_splits,
                     augment=cfg.augment, seed=cfg.seed,
                     max_samples=cfg.max_train_samples)
    va = TurnDataset(cfg.cache_dir, cfg.splits_file, "val", seed=cfg.seed)
    sampler = indic_sampler(tr, cfg.indic_oversample, cfg.seed) \
        if cfg.indic_oversample != 1.0 else None
    dl_kw = dict(num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"),
                 persistent_workers=cfg.num_workers > 0)
    train_dl = DataLoader(tr, batch_size=cfg.batch_size, sampler=sampler,
                          shuffle=sampler is None, drop_last=True, **dl_kw)
    val_dl = DataLoader(va, batch_size=cfg.batch_size * 2, shuffle=False, **dl_kw)
    print(f"train {len(tr):,}  val {len(va):,}  device {device}")

    # ---- model --------------------------------------------------------------
    model = build_model(cfg).to(device)
    mel_fn = LogMel().to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{cfg.arch}: {n_par/1e6:.2f}M params  multitask={cfg.multitask}")

    enc_p = [p for p in model.encoder_parameters() if p.requires_grad]
    head_p = [p for p in model.head_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": enc_p, "lr": cfg.encoder_lr},
         {"params": head_p, "lr": cfg.lr}], weight_decay=cfg.weight_decay)

    steps = max(1, len(train_dl) // cfg.grad_accum) * cfg.epochs
    warm = max(1, int(steps * cfg.warmup_ratio))

    def lr_lambda(s: int) -> float:
        if s < warm:
            return s / warm
        t = (s - warm) / max(1, steps - warm)
        return 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype is torch.float16))
    bce = nn.BCEWithLogitsLoss()
    bce_raw = nn.BCEWithLogitsLoss(reduction="none")

    def masked_bce(logits, target, mask):
        """Aux BCE over annotated rows only.

        Rows whose source corpus never carried midfiller/endfiller arrive with
        the label defaulted to 0.0 and mask 0.0; scoring them would teach the
        head "not a filler" from an absent label. Returns 0 for an all-unlabelled
        batch (and keeps the graph intact so backward still works)."""
        d = mask.sum()
        per = bce_raw(logits, target) * mask
        return per.sum() / d if d > 0 else per.sum() * 0.0

    run = None
    if cfg.wandb_project:
        import wandb
        run = wandb.init(project=cfg.wandb_project, name=cfg.name, config=asdict(cfg))

    best = -1.0
    history = []
    gstep = 0
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        running = 0.0
        for it, b in enumerate(train_dl):
            wav = b["wav"].to(device, non_blocking=True)
            y = b["y"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype,
                                enabled=amp_dtype is not None):
                mel = mel_fn(wav)
                if cfg.specaug:
                    mel = spec_augment(mel, cfg.spec_time_masks, cfg.spec_time_width,
                                       cfg.spec_freq_masks, cfg.spec_freq_width)
                out = model(mel)
                loss = bce(out["endpoint"].float(), y)
                if cfg.multitask:
                    fm = b["filler_mask"].to(device, non_blocking=True)
                    loss = loss + cfg.aux_weight * (
                        masked_bce(out["midfiller"].float(),
                                   b["midfiller"].to(device), fm)
                        + masked_bce(out["endfiller"].float(),
                                     b["endfiller"].to(device), fm))
                loss = loss / cfg.grad_accum
            scaler.scale(loss).backward()
            if (it + 1) % cfg.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]], 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                gstep += 1
            running += loss.item() * cfg.grad_accum
            if it % 50 == 0:
                print(f"  e{epoch} it{it}/{len(train_dl)} loss {running/(it+1):.4f}",
                      flush=True)
                if run:
                    run.log({"train/loss": running / (it + 1),
                             "lr": sched.get_last_lr()[0]}, step=gstep)

        if (epoch + 1) % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
            df = evaluate(model, mel_fn, val_dl, device, amp_dtype, va.df)
            m = core_metrics(df.y.values, df.p.values, 0.5)
            m["epoch"] = epoch
            m["train_loss"] = running / max(1, len(train_dl))
            m["secs"] = round(time.time() - t0, 1)
            history.append(m)
            print(f"[val] epoch {epoch}: " +
                  "  ".join(f"{k}={v:.4f}" for k, v in m.items()
                            if isinstance(v, float)))
            if run:
                run.log({f"val/{k}": v for k, v in m.items()
                         if isinstance(v, (int, float))}, step=gstep)
            score = m.get("pr_auc", m.get("acc", 0.0))
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg),
                            "val": m}, os.path.join(out_dir, "best.pt"))
                print(f"  saved best (pr_auc={best:.4f})")

    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    df = evaluate(model, mel_fn, val_dl, device, amp_dtype, va.df)
    with open(os.path.join(out_dir, "val_slices.md"), "w", encoding="utf-8") as fh:
        fh.write(to_markdown(slice_report(df)))
    print(f"\ndone -> {out_dir}")
    if run:
        run.finish()


if __name__ == "__main__":
    main()
