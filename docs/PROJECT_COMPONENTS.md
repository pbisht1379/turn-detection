# Turn detection for Hinglish voice agents: what this project demonstrates

One page per skill area, with the concrete evidence from the repo. Use the
last section to pick the framing for a given role.

## 1. The problem, and why it is a product problem first

A voice agent has to decide when the user has finished talking. Every agent
built on a VAD uses a fixed silence timeout, which is wrong in both
directions: it interrupts a user who paused to think, and it makes a user who
is done wait 700 ms of dead air.

The two errors are not equally bad. Interrupting the user (false positive)
breaks trust. Waiting one timeout (false negative) is a small delay. So the
headline metric is not accuracy, it is **false-positive rate at a fixed
false-negative rate (FNR <= 5%)**. The metric was chosen from user harm, not
from what is easy to compute.

Hinglish is its own problem: verb-final word order puts the completion cue at
the end, mid-sentence code switching flips acoustic register, and the filler
inventory (matlab, yaani, woh, ek minute) falls in pitch, which a naive model
reads as "done". The single failure mode the project targets is **a filler
right before the pause**, and the dataset has a flag for it, so it can be
measured.

## 2. Data thinking

**Metadata before audio.** The dataset is 41 GB. Parquet is columnar, so the
seven non-audio columns were pulled in a few MB and analysed before any audio
was downloaded. Every data decision was made from that table, in a notebook
that reads nothing else (`notebooks/metadata_analysis.ipynb`).

**Findings that changed the plan.**

| finding | evidence | consequence |
|---|---|---|
| zero real Hindi audio | 12,006 hin rows, 100% TTS | planned "real Hindi holdout" selects 0 rows; every Hindi number is TTS-Hindi; a hand-recorded set is the only real measurement |
| `endfiller=True` => incomplete, always | 0 of 72,052; exact 95% upper bound 4e-5 | the slice is single-class, report it as an interruption rate not accuracy; the column is half the label; the data has no counterexample so a model can learn the shortcut |
| filler annotations missing on whole corpora | every corpus 0% or 100% null; all real audio 100% null | structural missingness, do not impute; `bool(nan)` is True in Python, a plain cast would mislabel 47,603 real clips |
| midfiller looks useless marginally, is not | phi 0.03 marginal; given no endfiller, 0.885 vs 0.647 | Simpson-type masking; check the conditional table before calling two things independent |
| real audio is English plus one Spanish corpus | crosstab of real rows by corpus x language | a holdout must not remove all real audio of a language from training |
| language and corpus are confounded | 66 of 552 corpus x language x label cells non-empty | "per language" means "per TTS engine"; rows are clustered, a random split leaks |

**Statistician's habits used.** Wilson intervals on every rate. Effect size
(Cramer's V) over p-values at n = 271k. Exact bound for a zero cell.
Missingness classified before treatment. Finite-population reasoning for the
subset: keep all of the scarce strata (real, Indic), sample the abundant
part proportionally. Split sizes as a precision budget: val 6% ranks two
configs 1 pp apart with probability 0.99, test 8% gives +-0.5 pp, the
unseen-corpus holdout detects a 2 pp FPR rise at 80% power.

**Decisions on record.** Ten numbered decisions, each tied to the evidence,
collected at the end of the notebook. The pipeline executes them; the
notebook does not touch the pipeline's outputs.

## 3. Experimental design

- Five splits from a 120k subset: train / val / test / test_hin (TTS,
  labelled) / test_real_unseen (two real corpora held out whole).
- The official test repo (31,527 clips) stays sealed until the end, then is
  scored once per model. Every access to any held-out split is appended to
  `results/test_access.log` with timestamp and checkpoint. "We touched the
  test set once" is checkable.
- Threshold tuned on val at FNR <= 5%, frozen, applied unchanged.
- E0, a silence/energy logistic regression, is the control. If a neural model
  does not beat it, it has re-learned the timeout.
- Ablation ladder E1..E6, one change per rung, one training each.
- A final model retrained on train + test + test_hin after ranking, val and
  the unseen holdout kept out, one run on the official set.

## 4. Engineering

- Whisper-tiny encoder with the sinusoidal positional table truncated from
  1500 to 400 positions: 8 s of audio instead of 30 s padded, 3.75x less
  compute, same weights.
- Flat int16 waveform cache with an offset index, variable length, about
  half the disk of fixed padding; log-mels computed on the GPU per batch so
  waveform augmentation is free.
- Right-alignment (keep the last 8 s, left-pad) lives in one function and is
  asserted in the smoke test, because getting it backwards fails silently.
- Multi-task heads with a per-row mask so unannotated clips contribute
  nothing to the auxiliary loss.
- Assertions where silent failures happened: no split may be empty; no
  holdout may remove all real audio of a language from train; the final
  model may not train on val or the sealed holdout.
- Smoke test on procedurally generated audio: cache -> splits -> dataset ->
  both models -> training -> eval -> ONNX -> torch/ONNX parity. 16 checks,
  no network, two minutes.
- ONNX export, dynamic int8, single-thread CPU latency measured with the CPU
  model printed. int8 came out slower than fp32 on this machine (241 vs
  124 ms); recorded as a known issue rather than hidden.
- Long jobs launched as detached OS processes after two runs were killed by
  session restarts; every deletion archived first.

## 5. Problem-solving episodes

**The empty holdout.** The original plan reserved all real Hindi audio as
the final test set. Counting first showed there is none. Nothing in the code
would have complained until evaluation day. Fix: count before designing, and
assert on split sizes.

**The holdout that measured the wrong thing.** First unseen-corpus holdout
was `mundo_1` + `human_convcollector_1`. The model scored 0.689 on it, FNR
0.53. Diagnosis: `mundo_1` is the only real Spanish in the data, so holding
it out removed all real Spanish from training; 85% of the holdout measured a
language shift, not an unseen recording chain. The English part alone scored
0.822. Also the model's scores shifted wholesale on the new chain (mean
P(complete | complete) 0.92 -> 0.49) while ranking survived (AUC 0.82):
a calibration failure, not a discrimination failure. Fix: hold out two real
English corpora instead; encode the constraint as an assertion. Result 0.911.

**"Are we running out of memory?"** Two training runs died mid-epoch. Checked
the logs (no traceback, no CUDA OOM), Windows event log (no
resource-exhaustion events, no crashes), RAM headroom, and the fact that the
same config had completed the whole ladder two days earlier. Both deaths
coincided with session restarts killing the child process tree. Conclusion
from evidence, not from the pattern: not OOM. Fix: detached launches.

**Comparing against a model we could not run.** A published competitor
shipped only a 22 KB linear head; its 27B backbone was private. Instead of
giving up on the comparison, its 500-clip evaluation slice was reconstructed
from its own reported confusion matrix (recall 0.8347 = 202/242, precision
0.8145 = 202/248, accuracy 0.828 = 414/500 -> 242 positives / 258 negatives)
and verified exactly, then our models were scored on the identical slice.

**A wrong sentence in my own analysis.** The first version of the notebook
called the real audio "English-family" while its own output listed Spanish.
The lesson written into the notebook: the evidence was printed, the prose
ignored it. Now the constraint is an assertion, not a sentence.

## 6. Results

Official test set, 31,527 clips, thresholds from our val, nothing tuned here.

| model | acc | English | Hindi (TTS) | interrupts after filler | FPR@FNR5 |
|---|---:|---:|---:|---:|---:|
| E0 silence baseline | 0.666 | 0.582 | 0.721 | 29.0% | 0.707 |
| E2 whisper fine-tune | 0.928 | 0.944 | 0.928 | 2.4% | 0.096 |
| E5 + multitask | 0.932 | 0.946 | 0.942 | 1.9% | 0.086 |
| **E5_final (shipped)** | **0.933** | **0.946** | **0.949** | **1.7%** | **0.084** |
| E6 conv-GRU, 0.19 M params | 0.822 | 0.831 | 0.839 | 15.0% | 0.308 |

Pipecat's Smart Turn v3, same architecture, reports 94.3% English; this
model reaches 94.6% trained on 44% of the data. Internal test (0.934) and
official (0.932) agree, so the internal split was an honest estimate.
7.9 M params, 31.5 MB fp32 / 8.5 MB int8.

Honest reading: Indic oversampling alone (E3) hurt English by 2.7 pp and only
paid off combined with augmentation and the aux head. Vietnamese (0.81) and
Bengali (0.88) remain the weak languages; Bengali is oversampled, so sampling
did not fix it.

## 7. Limitations, said plainly

- All Hindi in the data is TTS. The project's target quantity is measured
  only by a small hand-recorded set with wide intervals.
- The data has no counterexample to "trailing filler = not done"; the model
  may rely on that shortcut and this data cannot detect it.
- Thresholds do not transfer across recording chains without recalibration.
- int8 is slower than fp32 on the test CPU; needs a different quantization
  path.
- No streaming evaluation; scored at pause candidates only.

## 8. How to present this per role

**Data scientist / statistician.** Lead with section 2. The metadata-first
recon, the zero-cell bound, the Simpson-type masking on midfiller, the
missingness classification, the split sizes derived from a precision budget,
and the decision register. The story is "every modelling decision traces to
a test on the data".

**ML engineer.** Lead with sections 3 and 4. Held-out protocol with an audit
log, ablation ladder with a control, masked multi-task loss, the positional
truncation trick, cache design, smoke test, ONNX export with measured
latency, assertions where things failed silently. The story is "reproducible
and checkable, not just accurate".

**Data engineer.** Sections 2 and 4. Columnar metadata pull to avoid 41 GB,
flat int16 cache with offsets, group-aware splits, NULL-safe loading, the
`bool(nan)` trap, detached long jobs, archive-before-delete. The story is
"the pipeline fails loudly and the data lineage is explicit".

**Product / analyst.** Sections 1, 6, 7. The metric chosen from user harm,
the one failure mode the product targets and how it is measured, results
against the public benchmark, and the limitations stated without spin. The
story is "we know what we can and cannot claim, and why".

**Any role, one line.** Built an 8 MB end-of-turn detector for Hinglish voice
agents that matches the public reference on its own benchmark, with a data
analysis that found the dataset could not measure the thing we cared about,
and said so.
