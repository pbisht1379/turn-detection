#!/usr/bin/env bash
# Full pipeline. Run from the repo root on the training machine.
#
#   bash scripts/run_all.sh            # default 120k-clip subset
#   TARGET=60000 bash scripts/run_all.sh
set -euo pipefail

TARGET="${TARGET:-120000}"
export HF_XET_HIGH_PERFORMANCE=1   # hf_transfer is retired; Xet replaces it

echo "=== 0. metadata recon (few MB, no audio) ==="
python -m turndet.data.metadata

echo "=== 1. build waveform cache (~${TARGET} clips) ==="
python -m turndet.data.build_cache --target "${TARGET}"

echo "=== 2. group-aware splits ==="
python -m turndet.data.splits

echo "=== 3. E0 baseline you must beat ==="
python scripts/baseline_silence.py || true

echo "=== 4. ablation ladder ==="
for cfg in E1_whisper_frozen E2_whisper_finetune E3_indic_sampling \
           E4_augment E5_multitask E6_tiny_convgru; do
  echo "--- ${cfg} ---"
  python train.py --config "configs/${cfg}.yaml"
done

echo "=== 5. final eval on untouched holdouts ==="
for cfg in E2_whisper_finetune E5_multitask E6_tiny_convgru; do
  python evaluate.py --ckpt "runs/${cfg}/best.pt" --split test
  python evaluate.py --ckpt "runs/${cfg}/best.pt" --split test_hin
  python evaluate.py --ckpt "runs/${cfg}/best.pt" --split test_real_unseen
done

echo "=== 6. export + quantize + benchmark ==="
python export_onnx.py --ckpt runs/E5_multitask/best.pt --out artifacts

echo "=== 7. ablation table ==="
python scripts/make_table.py

echo "done. launch the demo with:  python app.py"
