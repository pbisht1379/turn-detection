# Tiny Turn Detection for Hinglish Voice Agents

Audio-only end-of-turn detection: given the last 8 seconds before a pause,
decide whether the speaker is **done** (respond now) or **still thinking**
(keep listening). Built for Hindi–English code-switched speech, fillers and
hesitation pauses.

> **Links:** demo → _TODO Space URL_ · weights → _TODO model repo_ · code → this repo

---

## Why this is not just a VAD

A VAD answers *"is there speech energy right now?"*. Voice agents built on one
use a fixed silence timeout, which is wrong in both directions:

| Utterance | fixed 700 ms timeout | what we want |
|---|---|---|
| "mera account number… 4 5 6…" | interrupts the user | wait |
| "haan, theek hai." | 700 ms of dead air | respond in ~100 ms |

This model replaces the timeout with a learned decision over the acoustics of
*how* the speech stopped: final-syllable pitch contour, vowel elongation,
energy decay, filler phonetics, breath.

### Why Hinglish is its own problem

1. **SOV word order** — Hindi puts the verb, which carries the completion cue,
  last. Models trained on English SVO prosody learn the wrong template.
2. **Mid-sentence code-switching** — "toh basically मुझे ये चाहिए ki the
  delivery…" flips acoustic register mid-utterance.
3. **A different filler inventory** — *matlab*, *yaani*, *woh*, *aa…*,
  *ek minute*. These signal **incomplete**, yet many fall in pitch, which a
  naive model reads as **complete**.
4. **Tag particles** — "…hai na?", "…theek hai?" are complete but rise.
5. **Elongation as hesitation** — "mujheee…", sustained energy, clearly not done.

That last failure mode — **a filler right before the pause** — is what this
project targets, and the dataset's `endfiller` flag lets us measure it directly.

### The cost function is asymmetric

| Error | Consequence | Severity |
|---|---|---|
| **False positive** (says done, wasn't) | agent talks over the user | severe |
| **False negative** (says not done, was) | one fallback timeout of lag | mild |

So the headline metric is **FPR at a fixed FNR**, not bare accuracy, and the
decision threshold is tuned explicitly on validation data — never on test.

---

## Approach

**Model A (main).** Whisper-tiny **encoder only** + attention pooling +
multi-task linear heads. **7.9 M params**, 31 MB fp32 / **8.4 MB int8 ONNX**.

**Model B (contender).** A genuinely from-scratch depthwise-separable
conv + bi-GRU on log-mel. ~0.5 M params. The point is the trade-off curve, not
winning outright.

**Rejected:** wav2vec2 / WavLM / wav2vec2-BERT — too large for "tiny", and
Pipecat's own experiments already showed the Whisper encoder matches them at a
fraction of the size.

### Three targeted improvements

1. **Multi-task filler heads.** Also predict `midfiller` / `endfiller`
  (aux weight 0.3). Forces the encoder to represent filler phonetics instead
  of collapsing everything into a falling-pitch shortcut. Directly attacks the
  Hinglish failure mode, costs nothing at inference (aux heads are dropped on
  export).
2. **Indic-weighted sampling + domain augmentation.** Up-weight Indic languages
  4×, rebalance classes to 50/50, and augment with speed perturbation,
  SpecAugment, synthetic reverb, and an **8 kHz telephony round-trip with
  μ-law** — because Indian voice agents mostly run over phone lines.
3. **Explicit operating point + int8 quantization.** Threshold tuned on val at
  FNR ≤ 5%, calibration curve reported, then dynamic int8 ONNX for a ~3.7×
  size cut.

### The one trick that buys the latency

Whisper's encoder is hard-wired to 30 s of audio (3000 mel frames → 1500
positions). Feeding an 8 s clip means padding 22 s of silence — a **3.75× waste**.
We truncate the (sinusoidal, non-learned) positional embedding table to its
first 400 rows, which is exactly 8 s:

```python
enc.embed_positions.weight.data = enc.embed_positions.weight.data[:400]
enc.config.max_source_positions = 400
```

Same weights, same behaviour on the region we care about, ~4× less compute.
See `turndet/modeling/whisper_head.py`.

---

## Data

[`pipecat-ai/smart-turn-data-v3.2-train`](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train)
— 270,946 clips, 41.4 GB, 23 languages, 12 source corpora.

Label: `endpoint_bool` (True = turn complete). Also `midfiller`, `endfiller`,
`synthetic`, `language`, `dataset`.

Four decisions that shape everything downstream:

**1. Metadata first, audio second.** Parquet is columnar, so
`turndet/data/metadata.py` pulls the 7 non-audio columns across all shards in a
few MB instead of downloading 41 GB to count rows. Recon lands in
`results/data_recon.md`.

**2. Right-alignment.** The endpoint is at the **end** of the clip. We keep the
**last** 8 s and **left**-pad anything shorter. Getting this backwards silently
destroys accuracy, so it lives in exactly one function (`turndet/audio.py::right_align`)
and is asserted in the smoke test.

**3. Group-aware splits, never random.** A random split leaks speakers, TTS
voices and recording chains across train/test. We split by
`(dataset, language, label)` group and hold out three things: `test_hin`
(15% of Hindi — synthetic, because the recon found the dataset has **zero
real Hindi audio**, and we say so), `test_real_unseen` (the human_5 +
human_convcollector_1 corpora held out *entirely* — generalisation to
never-seen recording chains; both English, because mundo_1 is the only real
Spanish and holding it out would remove a whole language's real audio from
training), and a general stratified `test`. The real
Hinglish number this project is actually about can only come from the
hand-recorded eval set (`scripts/record_eval.py` → `scripts/evaluate_own.py`).
See `results/data_analysis.md` for the recon findings behind all of this.

**4. Report real-audio accuracy separately.** Much of this dataset is TTS
 (Chirp3, Rime). Training on TTS and evaluating on TTS is self-deception, so
every table breaks out `real audio only`.

Waveforms are cached as one flat int16 file plus an offset index — variable
length, so roughly half the disk of fixed 8 s padding. Log-mels are computed on
the GPU inside the training step, which keeps waveform-level augmentation
available at no cost.

---

## Results

Full tables: `results/official_test_report.md` (official test set, all models,
per-language, CIs) and `results/eval_*.md` (internal splits). Every access to a
held-out split is in `results/test_access.log`.

### Ablation on the official test set (`smart-turn-data-v3.2-test`, 31,527 clips)

Thresholds tuned on our internal `val` at FNR ≤ 5% and applied unchanged.
Nothing was chosen or tuned from this table.

| run | what changed | acc | acc_real | acc_hin_tts | **fpr_endfiller** ↓ | FPR@FNR5 ↓ | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | silence/energy logistic regression | 0.666 | 0.546 | 0.721 | 0.290 | 0.707 | 0.672 |
| E1 | Whisper encoder frozen | 0.902 | 0.928 | 0.903 | 0.052 | 0.145 | 0.958 |
| E2 | Whisper full fine-tune | 0.928 | 0.949 | 0.928 | 0.024 | 0.096 | 0.974 |
| E3 | + Indic-weighted sampling | 0.904 | 0.923 | 0.938 | 0.052 | 0.141 | 0.964 |
| E4 | + augmentation (speed/SpecAug/telephony) | 0.930 | 0.947 | 0.943 | 0.025 | 0.089 | 0.976 |
| **E5** | **+ multi-task filler heads** | **0.932** | **0.948** | **0.942** | **0.019** | **0.086** | **0.977** |
| E6 | tiny conv-GRU, from scratch (0.19 M) | 0.822 | 0.820 | 0.839 | 0.150 | 0.308 | 0.901 |
| E7 | Whisper arch, random init | not run | | | | | |
| **E5_final** | E5 recipe, retrained on train+test+test_hin (shipped) | **0.933** | 0.947 | **0.949** | **0.017** | **0.084** | 0.977 |

E5_final is the shipped model: same recipe as E5, +11% training data once
ranking was done, `val` kept for the threshold (0.424), `test_real_unseen`
kept sealed. It gains +0.1 pp overall (inside the CI) and +0.6 pp Hindi,
+1.8 pp Bengali, +1.4 pp Vietnamese — where the extra data went.

95% CI on accuracy is about ±0.3 pp at this n. English: E5 94.6% vs Smart Turn
v3's reported 94.3%, same architecture, trained on 44% of the data.

`fpr_endfiller` = how often the model interrupts a speaker who paused right
after a filler (every endfiller clip in this dataset is incomplete by
construction, so the slice measures exactly one thing; lower is better). **E0
exists to prove the neural models learn more than "how long was the pause"** —
it lands at 0.67, the neural rungs at 0.90+.

Honest reading of the ladder: E3 (Indic ×4 oversampling alone) *hurt* — English
−2.7 pp, overall −2.4 pp vs E2 — and only recovered once augmentation (E4) and
the aux head (E5) were added. Hindi went 0.928 → 0.938 → 0.943 → 0.942 across
E2→E5: real but small. Weakest languages for every model: Vietnamese (0.79)
and Bengali (0.86); Bengali is Indic and oversampled, so sampling did not fix it.

### Internal holdouts (our 120k subset, one access per model)

| run | `test` (9,121) | `test_hin` TTS (1,801) | `test_real_unseen` (4,206) |
|---|---:|---:|---:|
| E2 | 0.928 | 0.921 | 0.927 |
| E5 | 0.934 | 0.945 | 0.911 (FPR 0.036, FNR 0.141) |
| E6 | 0.824 | 0.829 | 0.840 |

`test_real_unseen` = two real English corpora (`human_5`, `human_convcollector_1`)
never seen in training. E5 loses ~2 pp and shifts *cautious* (FNR up, FPR down)
on an unseen recording chain — the cheap error. Internal `test` (0.934) and the
official set (0.932) agree, so the internal split was an honest estimate.

### Size / latency

| variant | params | size | CPU p50 | CPU p95 |
|---|---:|---:|---:|---:|
| E5_final, fp32 ONNX (`artifacts_final/`) | 7.9 M | 31.5 MB | 124 ms | 129 ms |
| E5_final, int8 ONNX (`artifacts_final/`) | 7.9 M | 8.5 MB | 241 ms | 245 ms |
| tiny conv-GRU, fp32 ONNX | 0.19 M | 0.8 MB | not benchmarked on real weights | |

Measured single-threaded after warm-up, p50/p95 over 200 runs, on an AMD
Ryzen laptop CPU (Family 25 Model 116). A latency number without the machine
is noise. **Known issue:** dynamic int8 is *slower* than fp32 here (219 vs
122 ms) — the quantized MatMul path is not winning on this CPU; size is the
only int8 benefit until that is fixed. The 12 ms Pipecat quotes is a different
machine and thread setting.

**Reference:** Pipecat's Smart Turn v3 — same Whisper-tiny-encoder recipe,
8 M params, 8 MB int8, ~12 ms CPU, English 94.3%, per-language 81–97%.

---

## Quick start

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1

# CUDA build for the RTX 4060 — do this BEFORE requirements.txt,
# otherwise pip installs the CPU-only wheel and every config trains on CPU
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# MUST print: True NVIDIA GeForce RTX 4060 ...
# If it prints False, you are on the +cpu wheel -- reinstall from the line above.
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

The cu130 index is what currently carries torch 2.13; cu126 also works. Older
channels (cu124 and earlier) no longer publish recent torch builds, so pip
silently resolves to something old or falls back to the CPU wheel.

On macOS/Linux the only difference is `python3 -m venv .venv && source .venv/bin/activate`.

### Run

```powershell
# 1. verify the whole pipeline offline first (~2 min, no dataset, no network)
python scripts\\smoke_test.py

# 2. the real thing
python scripts\\run_all.py --target 120000
python scripts\\run_all.py --target 60000 --workers 4     # faster first pass
python scripts\\run_all.py --from train                   # resume at a stage
python scripts\\run_all.py --only metadata                # just the recon
```

`scripts/run_all.sh` is the same pipeline for anyone on bash; `run_all.py` is
the one that works everywhere.

### Step by step

```powershell
python -m turndet.data.metadata                       # recon, a few MB
python -m turndet.data.build_cache --target 120000    # audio for the subset
python -m turndet.data.splits                         # group-aware splits
python scripts\\baseline_silence.py                    # E0
python train.py --config configs\\E5_multitask.yaml
python evaluate.py --ckpt runs\\E5_multitask\\best.pt --split test_hin
python export_onnx.py --ckpt runs\\E5_multitask\\best.pt --out artifacts
python app.py --model artifacts_final\\turn_detector_fp32.onnx --threshold 0.424   # shipped model
```

Using it in a pipeline:

```python
from turndet.inference import TurnDetector

det = TurnDetector("artifacts/turn_detector_int8.onnx", threshold=0.62)
r = det(wav_float32, sample_rate=16000)   # last 8 s before the pause
if r["complete"]:
    respond()
```

---

## Repo layout

```
turndet/
  config.py            constants + TrainConfig (single source of truth)
  audio.py             log-mel front-end + right-alignment
  augment.py           speed / telephony / reverb / noise / SpecAugment
  metrics.py           FPR@FNR, slice reports, the asymmetric-cost view
  inference.py         one inference path for demo, bench and integration
  data/
    metadata.py        columnar metadata pull + Day-0 recon
    build_cache.py     subset selection + flat int16 waveform cache
    splits.py          group-aware splits, Hindi-real holdout
    dataset.py         Dataset + Indic-weighted sampler
  modeling/
    whisper_head.py    Model A (+ the positional-embedding truncation)
    tiny_convgru.py    Model B + build_model()
train.py  evaluate.py  export_onnx.py  app.py
configs/E1..E7.yaml    one file per ablation rung
scripts/
  smoke_test.py        12 end-to-end checks on synthetic audio, no network
  baseline_silence.py  E0
  make_table.py        collects runs into results/ablation.md
  run_all.sh
```

## Reproducibility

`scripts/smoke_test.py` runs the full pipeline on procedurally generated audio
whose label is genuinely recoverable — cache → splits → dataset → both models →
training → eval → ONNX → torch/ONNX numeric parity. It needs no network and no
dataset, and it asserts the things that fail silently (right-alignment
direction, mel shape, attention weights summing to 1, hand-computed FPR/FNR).

Every experiment is a yaml in `configs/`. Seeds are fixed. The threshold is
tuned on `val` and applied unchanged to `test`, and the eval output says so.

## Limitations

- Trained on a subset, not the full 271k — a compute-budget choice, stated openly.
- **All Hindi in this dataset is TTS** (12,006 rows, 100% Chirp3), so every
  Hindi number here is TTS-Hindi accuracy; the hand-recorded eval set is small
  (~50 clips), so its numbers are directional, not definitive.
- **`endfiller=True` ⇒ incomplete by construction** (0/72,052 complete), so the
  model can partly learn "trailing filler = not done" as a shortcut and this
  dataset contains no counterexamples to punish over-reliance on it.
- No true streaming evaluation: we score at pause candidates, not continuously.
- int8 dynamic quantization helps the transformer but **hurts** the conv-GRU
  (quantized GRU kernels are poorly optimized) — measured, not assumed.

## What I'd do with another week

Quantization-aware training instead of post-hoc dynamic; prosody channels
(log-F0, energy) appended to the mel; a real streaming harness measuring
time-to-response on full dialogues; and a hand-recorded in-domain Hinglish eval
set, which is the single highest-value missing piece.

## Credit

Dataset and the reference recipe come from Pipecat's
[smart-turn](https://github.com/pipecat-ai/smart-turn) project
([v3 writeup](https://www.daily.co/blog/announcing-smart-turn-v3-with-cpu-inference-in-just-12ms/)).
This repo is an independent re-implementation with a Hinglish focus; the
training code, data pipeline, augmentation, multi-task head and evaluation are
written from scratch here.
