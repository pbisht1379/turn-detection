#!/usr/bin/env python
"""Gradio demo — record or upload, get P(turn complete) and the latency.

  python app.py --model artifacts/turn_detector_int8.onnx --threshold 0.62

Deployable as-is to a Hugging Face Space (CPU basic tier is enough).
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np

DESCRIPTION = """
# Turn Detection for Hinglish Voice Agents

Audio-only end-of-turn detection: given the last 8 seconds before a pause,
is the speaker **done** (respond now) or just **thinking** (keep listening)?

A plain VAD only knows "speech stopped". This model listens to *how* it
stopped — final-syllable pitch, vowel elongation, filler phonetics — which is
what separates *"mera naam Priyank hai"* (done) from *"mera naam… matlab…"*
(still going).

Costs of the two mistakes are not symmetric, so the threshold is tuned to keep
false "done" calls (the agent talking over you) low.
"""


def build(model_path: str, threshold: float, device: str = "cpu"):
    import gradio as gr

    from turndet.inference import TurnDetector

    det = TurnDetector(model_path, threshold=threshold, device=device)

    def run(audio):
        if audio is None:
            return "—", {}, "Record or upload something first."
        sr, wav = audio
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if np.issubdtype(np.asarray(audio[1]).dtype, np.integer):
            wav = wav / 32768.0
        r = det(wav, sample_rate=sr)
        p = r["p_complete"]
        verdict = ("🟢 COMPLETE — respond now" if p >= threshold
                   else "🟡 INCOMPLETE — keep listening")
        detail = (f"P(complete) = **{p:.3f}**  ·  threshold {threshold:.2f}  ·  "
                  f"inference **{r['ms']:.1f} ms** ({device.upper()}, incl. mel)\n\n"
                  f"Model: `{os.path.basename(model_path)}`")
        return verdict, {"complete": p, "incomplete": 1 - p}, detail

    examples = sorted(glob.glob("examples/*.wav"))
    with gr.Blocks(title="Hinglish Turn Detection") as demo:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="numpy",
                                 label="Speak, then stop")
                btn = gr.Button("Detect", variant="primary")
            with gr.Column():
                verdict = gr.Textbox(label="Verdict", lines=1)
                probs = gr.Label(label="Probabilities", num_top_classes=2)
                detail = gr.Markdown()
        if examples:
            gr.Examples(examples=examples, inputs=audio, label="Try these")
        btn.click(run, inputs=audio, outputs=[verdict, probs, detail])
        audio.stop_recording(run, inputs=audio, outputs=[verdict, probs, detail])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    # fp32 first: on this CPU dynamic int8 is slower than fp32 (see README)
    default = next((p for p in ["artifacts_final/turn_detector_fp32.onnx",
                                "artifacts_final/turn_detector_int8.onnx",
                                "artifacts/turn_detector_int8.onnx",
                                "artifacts/turn_detector_fp32.onnx",
                                "runs/E5_final/best.pt",
                                "runs/E5_multitask/best.pt"] if os.path.exists(p)),
                   "artifacts/turn_detector_int8.onnx")
    ap.add_argument("--model", default=default)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="cuda is for interactive use; report CPU latency")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.model):
        raise SystemExit(f"model not found: {a.model}\n"
                         "train first, then `python export_onnx.py --ckpt ...`")
    build(a.model, a.threshold, a.device).launch(share=a.share)


if __name__ == "__main__":
    main()
