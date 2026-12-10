#!/usr/bin/env python
"""Export to ONNX, quantize to int8, and benchmark CPU latency honestly.

  python export_onnx.py --ckpt runs/E5_multitask/best.pt --out artifacts/

Design note: the ONNX graph takes the log-mel (1, 80, 800), not raw audio.
torch.stft exports unreliably across opsets, and the mel itself costs well under
a millisecond in numpy/torch. `turndet/inference.py` owns the mel step so that
training, evaluation and the demo share one code path.

Latency is measured single-threaded after warm-up, reported as p50/p95, with the
CPU model printed alongside — a latency number without the machine is noise.
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np
import torch

from turndet.config import N_FRAMES, N_MELS
from evaluate import load_ckpt


class ExportWrapper(torch.nn.Module):
    """Single output: P(complete). Aux heads are training-time only."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, mel):
        return torch.sigmoid(self.model(mel)["endpoint"])


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def bench(sess, x: np.ndarray, n: int = 200) -> tuple[float, float]:
    name = sess.get_inputs()[0].name
    for _ in range(20):
        sess.run(None, {name: x})
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        sess.run(None, {name: x})
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--skip-bench", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model, cfg = load_ckpt(a.ckpt, torch.device("cpu"))
    wrap = ExportWrapper(model).eval()
    dummy = torch.randn(1, N_MELS, N_FRAMES)

    fp32 = os.path.join(a.out, "turn_detector_fp32.onnx")
    kw = dict(opset_version=a.opset, input_names=["mel"],
              output_names=["p_complete"],
              dynamic_axes={"mel": {0: "batch"}, "p_complete": {0: "batch"}})
    # The torch>=2.9 dynamo exporter writes weights to a side-car .onnx.data file
    # and emits a graph that onnxruntime's dynamic quantizer rejects with a
    # ShapeInferenceError. The TorchScript exporter produces a single
    # self-contained file that quantizes cleanly, so prefer it and fall back.
    try:
        torch.onnx.export(wrap, (dummy,), fp32, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(wrap, (dummy,), fp32, **kw)
    print(f"fp32 -> {fp32}  ({os.path.getsize(fp32)/1e6:.1f} MB)")

    int8 = os.path.join(a.out, "turn_detector_int8.onnx")
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from onnxruntime.quantization.shape_inference import quant_pre_process
        # symbolic shape inference + folding; without this, graphs containing
        # GRU/BatchNorm fail dynamic quantization with a ShapeInferenceError
        prepped = os.path.join(a.out, "_prepped.onnx")
        try:
            quant_pre_process(fp32, prepped, skip_symbolic_shape=False)
        except Exception as e:
            print(f"  (quant_pre_process fell back: {e})")
            prepped = fp32
        quantize_dynamic(prepped, int8, weight_type=QuantType.QInt8)
        if prepped != fp32 and os.path.exists(prepped):
            os.remove(prepped)
        print(f"int8 -> {int8}  ({os.path.getsize(int8)/1e6:.1f} MB)")
    except Exception as e:
        print(f"int8 quantization skipped: {e}")
        int8 = None

    n_par = sum(p.numel() for p in model.parameters())
    print(f"params: {n_par/1e6:.2f}M")

    if a.skip_bench:
        return
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    x = dummy.numpy()
    print(f"\nCPU: {cpu_name()}  (single thread)")
    lines = [f"| variant | size MB | p50 ms | p95 ms |", "|---|---:|---:|---:|"]
    for tag, path in [("fp32", fp32), ("int8", int8)]:
        if not path:
            continue
        sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        p50, p95 = bench(sess, x)
        mb = os.path.getsize(path) / 1e6
        print(f"  {tag}: {mb:.1f} MB  p50 {p50:.1f} ms  p95 {p95:.1f} ms")
        lines.append(f"| {tag} | {mb:.1f} | {p50:.1f} | {p95:.1f} |")
    with open(os.path.join(a.out, "latency.md"), "w") as fh:
        fh.write(f"CPU: `{cpu_name()}`, single thread, {n_par/1e6:.2f}M params\n\n"
                 + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
