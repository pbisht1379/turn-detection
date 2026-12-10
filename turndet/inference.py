"""Single inference path shared by the demo, the benchmark and any integration.

    from turndet.inference import TurnDetector
    det = TurnDetector("artifacts/turn_detector_int8.onnx")
    print(det(wav_float32_16k))     # -> {"p_complete": 0.93, "ms": 11.4}

Accepts either an ONNX file or a PyTorch checkpoint so the demo works before
you have exported anything.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .audio import LogMel, right_align
from .config import MAX_SAMPLES, SAMPLE_RATE


class TurnDetector:
    def __init__(self, path: str, threshold: float = 0.5, device: str = "cpu"):
        self.threshold = threshold
        # CPU single-thread is the DEFAULT on purpose: a turn detector ships
        # next to ASR on a CPU box, so that is the latency worth reporting.
        # device="cuda" is for interactive use only -- never quote its numbers
        # as the deployment figure.
        self.device = torch.device(device)
        self.mel = LogMel().eval().to(self.device)
        self.kind = "onnx" if path.endswith(".onnx") else "torch"
        if self.kind == "onnx":
            import onnxruntime as ort
            so = ort.SessionOptions()
            want = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if self.device.type == "cuda" else ["CPUExecutionProvider"])
            have = ort.get_available_providers()
            missing = [p for p in want if p not in have]
            if missing:
                raise SystemExit(
                    f"onnxruntime has no {missing[0]}. The PyPI "
                    "`onnxruntime` wheel is CPU-only; CUDA needs "
                    "`onnxruntime-gpu`:\n"
                    "  pip uninstall -y onnxruntime\n"
                    "  pip install onnxruntime-gpu\n"
                    "Or point --model at a .pt checkpoint, which uses "
                    "torch and needs no extra wheel.")
            if self.device.type != "cuda":
                so.intra_op_num_threads = 1
            self.sess = ort.InferenceSession(path, so, providers=want)
            self.in_name = self.sess.get_inputs()[0].name
        else:
            from evaluate import load_ckpt
            self.model, _ = load_ckpt(path, self.device)
            self.model.eval()

    @torch.no_grad()
    def __call__(self, wav: np.ndarray, sample_rate: int = SAMPLE_RATE,
                 return_attn: bool = False) -> dict:
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1) if wav.shape[-1] <= 8 else wav.mean(axis=0)
        peak = float(np.abs(wav).max() or 1.0)
        if peak > 1.0:
            wav = wav / peak
        if sample_rate != SAMPLE_RATE:
            import torchaudio
            wav = torchaudio.functional.resample(
                torch.from_numpy(wav), sample_rate, SAMPLE_RATE).numpy()
        wav = right_align(wav, MAX_SAMPLES)

        t0 = time.perf_counter()
        mel = self.mel(torch.from_numpy(wav.copy()).unsqueeze(0).to(self.device))
        attn = None
        if self.kind == "onnx":
            p = float(self.sess.run(
                None, {self.in_name: mel.cpu().numpy()})[0].ravel()[0])
        else:
            out = self.model(mel, return_attn=return_attn)
            p = float(torch.sigmoid(out["endpoint"].float()).item())
            if return_attn:
                attn = out["attn"][0].cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()          # else ms measures launch, not work
        ms = (time.perf_counter() - t0) * 1000
        return {"p_complete": p, "complete": p >= self.threshold,
                "ms": ms, "attn": attn}
