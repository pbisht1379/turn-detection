#!/usr/bin/env python
"""Cross-platform pipeline runner (Windows / macOS / Linux).

  python scripts/run_all.py
  python scripts/run_all.py --target 60000 --workers 4
  python scripts/run_all.py --from train          # resume at a stage
  python scripts/run_all.py --only data           # just the data stages

Stages: metadata -> cache -> splits -> baseline -> train -> eval -> export -> table
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable

LADDER = ["E1_whisper_frozen", "E2_whisper_finetune", "E3_indic_sampling",
          "E4_augment", "E5_multitask", "E6_tiny_convgru"]
FINAL = ["E2_whisper_finetune", "E5_multitask", "E6_tiny_convgru"]
BEST = "E5_multitask"
STAGES = ["metadata", "cache", "splits", "baseline", "train", "eval",
          "export", "table"]


def run(args: list[str], label: str, required: bool = True) -> bool:
    print(f"\n{'=' * 70}\n>> {label}\n   {' '.join(args)}\n{'=' * 70}", flush=True)
    t = time.time()
    r = subprocess.run([PY] + args, cwd=ROOT)
    mins = (time.time() - t) / 60
    if r.returncode != 0:
        print(f"\n!! {label} failed (exit {r.returncode}) after {mins:.1f} min")
        if required:
            sys.exit(r.returncode)
        return False
    print(f"\n<< {label} done in {mins:.1f} min")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=120_000,
                    help="number of clips to cache")
    ap.add_argument("--workers", type=int, default=None,
                    help="DataLoader workers (Windows: 4 is usually the sweet spot)")
    ap.add_argument("--from", dest="start", choices=STAGES, default="metadata")
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--ladder", default=",".join(LADDER),
                    help="comma list of configs to train")
    a = ap.parse_args()

    # hf_transfer is retired; Xet is the current fast-download path
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if a.workers is None and os.name == "nt":
        a.workers = 4          # Windows spawns processes; 8+ costs more than it gains
    wk = ["--num-workers", str(a.workers)] if a.workers is not None else []

    todo = [a.only] if a.only else STAGES[STAGES.index(a.start):]
    ladder = [c for c in a.ladder.split(",") if c]
    print(f"stages: {' -> '.join(todo)}")

    if "metadata" in todo:
        run(["-m", "turndet.data.metadata"], "metadata recon (a few MB, no audio)")
    if "cache" in todo:
        run(["-m", "turndet.data.build_cache", "--target", str(a.target)],
            f"build waveform cache (~{a.target:,} clips)")
    if "splits" in todo:
        run(["-m", "turndet.data.splits"], "group-aware splits")
    if "baseline" in todo:
        run(["scripts/baseline_silence.py"], "E0 silence baseline", required=False)
    if "train" in todo:
        for cfg in ladder:
            run(["train.py", "--config", f"configs/{cfg}.yaml"] + wk, f"train {cfg}")
    if "eval" in todo:
        for cfg in FINAL:
            if not os.path.exists(os.path.join(ROOT, "runs", cfg, "best.pt")):
                print(f"(skipping eval for {cfg}: no checkpoint)")
                continue
            for split in ("test", "test_hin", "test_real_unseen"):
                run(["evaluate.py", "--ckpt", f"runs/{cfg}/best.pt",
                     "--split", split], f"eval {cfg} on {split}", required=False)
    if "export" in todo:
        run(["export_onnx.py", "--ckpt", f"runs/{BEST}/best.pt", "--out", "artifacts"],
            "ONNX export + int8 + latency", required=False)
    if "table" in todo:
        run(["scripts/make_table.py"], "ablation table", required=False)

    print("\nAll done. Launch the demo with:\n"
          "  python app.py --model artifacts/turn_detector_int8.onnx")


if __name__ == "__main__":
    main()
