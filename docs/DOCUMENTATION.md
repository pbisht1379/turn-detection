# Hinglish turn detection — work strategy and results

Full record of how the project was run and what it produced, in the order the
work actually happened: load, analyse, then every further operation as an
execution of a decision made in the analysis.

- Task: given the last 8 s of audio before a pause, decide if the speaker is
  done (respond now) or still thinking (keep listening). Built for
  Hindi–English code-switched speech.
- Shipped model: `runs/E5_final/best.pt` → `artifacts_final/` ONNX.
  7.9 M params, 31.5 MB fp32 / 8.5 MB int8, threshold 0.424.
- Headline: 0.933 accuracy on the official test set (31,527 clips),
  English 94.6% vs the public reference's 94.3%, interrupts a speaker who
  paused after a filler 1.7% of the time vs the baseline's 29%.

---

## 0. Operating principles

1. **Metadata before audio.** All data decisions come from the metadata
   table, pulled in MB, before a byte of audio is downloaded.
2. **Decisions before operations.** The analysis notebook ends in numbered
   decisions (D1–D10). Every later operation executes one of them. Nothing
   downstream re-decides anything from data the models are tested on.
3. **Held-out discipline is checkable, not promised.** Thresholds frozen on
   val. Every access to a `test*` split is appended to
   `results/test_access.log` with timestamp and checkpoint.
4. **Assert where things fail silently.** Every silent failure we hit became
   an assertion: empty splits, holdouts that delete a language's real audio,
   final models training on val.
5. **A control for the trivial explanation.** E0 (silence/energy logistic
   regression) exists so "the model learned the pause length" is testable.
6. **Report the honest reading.** Rungs that hurt, slices that are
   single-class, numbers that cannot be measured — stated, not smoothed.
7. **Test-run before real run.** A 2-minute synthetic smoke test covers
   cache → splits → dataset → both models → training → eval → ONNX parity;
   real configs get a 1-epoch/512-clip dry run before hours of training.

---

## 1. Phase 1 — Load

One operation. `python -m turndet.data.metadata` pulls the seven non-audio
columns of `pipecat-ai/smart-turn-data-v3.2-train` across all shards.
Parquet is columnar, so this is a few MB instead of 41 GB.

Result: `cache/metadata.parquet`, 270,946 rows × 9 columns
(id, language, dataset, endpoint_bool, synthetic, midfiller, endfiller,
shard, row_in_shard).

The official test repo's metadata is fetched alongside but placed on a
forbidden list: the analysis notebook's loader refuses to open it, and it
stays sealed until the final evaluation.

## 2. Phase 2 — Metadata analysis (`notebooks/metadata_analysis.ipynb`)

Exploratory, first principles: look at the table, let questions arise, test
each, record the inference. Six questions came up.

| # | question | test | result | inference |
|---|---|---|---|---|
| 1 | is the label balanced | Wilson CI; χ² by corpus/language/synthetic, read Cramér's V not p (n=271k) | 49.6%; corpora 43–52%; V = 0.014 / 0.007 / 0.001 | balanced by design; slice accuracies comparable; no rebalancing |
| 2 | composition | counts, HHI, real × language crosstab | 82.4% TTS; chirp3_1 = 54% of rows; 2.7 effective corpora; real audio = 43,617 English + 3,986 Spanish (`mundo_1`), nothing else | blended numbers are chirp3 numbers; data is clustered; a real-audio holdout must not delete a language from train |
| 3 | where are the nulls | null rate per corpus | every corpus 0% or 100% null; all real audio 100% null; `bool(nan)` is True | structural missingness — never impute; filler slices describe TTS only; a careless cast mislabels 47,603 real clips |
| 4 | fillers vs label | 2×2 tables, exact zero-cell bound, conditional table | endfiller ⇒ incomplete in 0/72,052 (95% bound 4e-5); midfiller marginal phi 0.03 but 0.885 vs 0.647 given no endfiller | endfiller is half the label and its slice is single-class; midfiller is the real, non-deterministic signal; marginal association was Simpson-masked |
| 5 | real Hindi | count | 12,006 hin rows, 0 real, all one TTS engine; mar/ben same | the target quantity is not in this dataset; every Hindi number is TTS-Hindi |
| 6 | clustering | (corpus, language, label) cells | 66 of 552 filled, smallest 323 | language ≡ corpus; row-level random splits leak; stratify on the full triple (safe: every cell ≥323) |

### Decisions (all made here, executed later)

| # | decision | from |
|---|---|---|
| D1 | headline metric = FPR at FNR ≤ 5% (false positive = agent interrupts, the costly error); accuracy + PR-AUC alongside; n on every slice | q1 |
| D2 | store `has_filler` per row; mask unannotated rows out of the aux loss; report "filler unannotated" as its own slice | q3 |
| D3 | report the endfiller slice as `fpr_endfiller` (interruption rate after a filler); state the shortcut risk: the data has no counterexample to "trailing filler = not done" | q4 |
| D4 | keep both aux heads for the ablation; midfiller is the credited signal; aux weight 0.3 | q4 |
| D5 | `test_hin` = 15% of Hindi, labelled TTS everywhere; a hand-recorded Hinglish set is the only real measurement; split builder asserts non-empty splits | q5 |
| D6 | subset to 120k: keep all real (47,603) + all Indic (26,427), proportional stratified fill of the rest | q2, q5 |
| D7 | stratified val 6% / test 8%; `test_real_unseen` = `human_5` + `human_convcollector_1` (whole corpora, both English); assertion: no language loses all its real audio from train | q2, q6 |
| D8 | threshold tuned on val at FNR ≤ 5%, frozen; every test-split evaluation logged | — |
| D9 | E0 baseline kept as control | — |
| D10 | after ranking: retrain winner on train + test + test_hin, keep val and `test_real_unseen` out, evaluate once on the official test repo — the one comparable number | q2 (subset bias) |

Split sizes as a precision budget: val ranks two configs 1 pp apart with
probability 0.99; test gives ±0.5 pp on accuracy; the unseen-corpus holdout
detects a 2 pp FPR rise at 80% power.

## 3. Phase 3 — Operations

Each numbered operation executes the decision in brackets.

### 3.1 Cache build [D6]

`build_cache.py --target 120000`: audio for the 120k subset into a flat
int16 file + offset index. 211 hours, mean clip 6.34 s, ~45% at the 8 s cap.
Variable-length storage ≈ half the disk of fixed padding; log-mels computed
on the GPU per batch so waveform augmentation costs nothing.

### 3.2 Splits [D5, D7]

`python -m turndet.data.splits`:

| split | n | P(complete) | %real | %hin |
|---|---:|---:|---:|---:|
| train | 98,580 | 0.496 | 38.1% | 9.0% |
| val | 6,292 | 0.495 | 38.1% | 9.0% |
| test | 9,121 | 0.495 | 38.1% | 9.0% |
| test_hin | 1,801 | 0.493 | 0% (TTS) | 100% |
| test_real_unseen | 4,206 | 0.510 | 100% | 0% |

Assertions run at build time: all five splits non-empty; holdout corpora
appear only in `test_real_unseen`; every language with real audio keeps real
audio in train. Duration-vs-label check on train only: AUC 0.50 — the label
is not in the clip length.

### 3.3 E0 baseline run [D9]

Logistic regression on 7 silence/energy features. Test acc 0.638, official
0.666, FPR@FNR5 0.71. The floor the neural models must clear.

### 3.4 Ablation ladder, six training runs

One change per rung, ~4–5 min/epoch on an RTX 4060 laptop, checkpoint by
best val PR-AUC:

| run | change | best val acc | val PR-AUC |
|---|---|---:|---:|
| E1 | Whisper-tiny encoder, frozen | 0.907 | 0.958 |
| E2 | full fine-tune | 0.928 | 0.976 |
| E3 | + Indic ×4 sampling | 0.914 | 0.965 |
| E4 | + augmentation (speed/SpecAug/telephony) | 0.933 | 0.976 |
| E5 | + multi-task filler heads | 0.936 | 0.978 |
| E6 | tiny conv-GRU from scratch, 0.19 M | 0.835 | 0.906 |

Engineering inside the runs: positional-embedding table truncated 1500→400
(8 s instead of 30 s padded, 3.75× less compute, same weights);
right-alignment in exactly one asserted function; aux loss masked per row
[D2]; `train.py` refuses `val`/`test_real_unseen` in its training splits.

### 3.5 Internal holdout evaluations [D8]

One access per model per split, all logged:

| run | test | test_hin (TTS) | test_real_unseen |
|---|---:|---:|---:|
| E2 | 0.928 | 0.921 | 0.927 |
| E5 | 0.934 | 0.945 | 0.911 (FPR 0.036) |
| E6 | 0.824 | 0.829 | 0.840 |

E5 loses ~2 pp on a never-seen recording chain and shifts cautious (FNR up,
FPR down) — the cheap error direction.

### 3.6 Official test report, all models

`scripts/official_test_report.py`: caches the entire official repo
(31,527 clips, 0 decode failures), scores every model with its val-frozen
threshold, one report. Nothing tuned from it.

| model | acc [95% CI] | English | Hindi (TTS) | fpr_endfiller ↓ | FPR@FNR5 ↓ | PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| E0 | 0.666 [.661, .671] | 0.582 | 0.721 | 0.290 | 0.707 | 0.672 |
| E1 | 0.902 | 0.925 | 0.903 | 0.052 | 0.145 | 0.958 |
| E2 | 0.928 | 0.944 | 0.928 | 0.024 | 0.096 | 0.974 |
| E3 | 0.904 | 0.917 | 0.938 | 0.052 | 0.141 | 0.964 |
| E4 | 0.930 | 0.946 | 0.943 | 0.025 | 0.089 | 0.976 |
| E5 | 0.932 | 0.946 | 0.942 | 0.019 | 0.086 | 0.977 |
| **E5_final** | **0.933 [.930, .936]** | **0.946** | **0.949** | **0.017** | **0.084** | 0.977 |
| E6 | 0.822 | 0.831 | 0.839 | 0.150 | 0.308 | 0.901 |

Honest reading: E3 alone hurt (English −2.7 pp vs E2) and only paid off with
E4+E5 on top; Hindi gained 0.928 → 0.949 across the ladder. Weakest
languages everywhere: Vietnamese 0.81, Bengali 0.88 — Bengali is oversampled,
so sampling did not fix it. Internal test (0.934) and official (0.932) agree,
so the internal split was an honest estimate.

### 3.7 Final model [D10]

`configs/E5_final.yaml`: E5's recipe on train + test + test_hin (109,502
clips), val kept for selection and threshold (0.424), `test_real_unseen`
sealed. Best epoch 6, val 0.935 / PR-AUC 0.978. One official run: **0.933**,
gains where the extra data went (Hindi +0.6 pp, Bengali +1.8, Vietnamese
+1.4). Exported to `artifacts_final/`.

### 3.8 Export and latency

Single thread, warm, 200 runs, AMD Ryzen laptop CPU:
fp32 31.5 MB / 124 ms p50 · int8 8.5 MB / 241 ms p50. **int8 is slower than
fp32 on this CPU** — measured, recorded as a known issue; `app.py` defaults
to fp32.

## 4. Comparisons

| reference | reported | note |
|---|---|---|
| Pipecat Smart Turn v3 (same architecture, 8 M) | 94.3% English, 81–97% per language, on this test set | we reach 94.6% English trained on 44% of the data |
| neo-lab smart-turn (Whisper-large-v3 + 27B Qwen, linear head) | 82.8% acc / ROC-AUC 0.897 on its 500-clip English slice | its backbone is private; its eval slice was reconstructed exactly from its published confusion matrix (242 pos / 258 neg) and matched |

## 5. Incidents and what they changed

| incident | diagnosis | change made |
|---|---|---|
| planned `test_hin_real` holdout selected 0 rows | counted the metadata: no real Hindi exists | count before designing; non-empty assertion in the split builder |
| first unseen-corpus holdout collapsed (0.689, FNR 0.53) | held-out `mundo_1` was the only real Spanish → measured a language shift, not an unseen chain; plus a calibration shift (mean P(complete\|complete) 0.92→0.49, AUC intact) | holdout re-chosen (two English corpora → 0.911); stratum-preservation assertion; recalibration caveat in README |
| two training runs died mid-epoch, OOM suspected | no traceback, no CUDA OOM, no Windows resource events; deaths coincided with session restarts killing the process tree | long jobs launched as detached OS processes |
| notebook prose said "English-family" real audio while its own output listed Spanish | evidence printed, prose ignored it | the constraint became an assertion, not a sentence |
| naive `bool()` on nullable filler columns | `bool(nan)` is True → would mislabel all real clips | explicit `has_filler` flag through cache, loss, and reports |

## 6. Verification and reproducibility

- `scripts/smoke_test.py`: 16 end-to-end checks on synthetic audio whose
  label is genuinely recoverable — no network, ~2 min.
- Every experiment is a yaml in `configs/`; seeds fixed; thresholds and their
  provenance printed in every eval output.
- `results/test_access.log`: the complete access history of every held-out
  split.
- Reproduce end-to-end:

```
python -m turndet.data.metadata                # phase 1
# run notebooks/metadata_analysis.ipynb        # phase 2
python -m turndet.data.build_cache --target 120000
python -m turndet.data.splits
python scripts/run_all.py --from baseline      # E0 + ladder + evals + export
python scripts/official_test_report.py         # all models, official set
python train.py --config configs/E5_final.yaml
python scripts/official_test_report.py         # appends E5_final
```

## 7. Limitations and open items

- All Hindi in the data is TTS; the target quantity is measured only by the
  hand-recorded set (`scripts/record_eval.py`) — still to be recorded, ~50
  clips, ±11 pp intervals, directional only.
- No counterexample exists to "trailing filler = not done"; the shortcut is
  undetectable in this data.
- Thresholds need per-deployment recalibration on a small in-domain sample.
- int8 quantization path needs rework (slower than fp32 on the test CPU).
- No streaming evaluation — scored at pause candidates, not continuously.
- README demo/weights links still TODO.

## 8. Key files

| file | role |
|---|---|
| `notebooks/metadata_analysis.ipynb` | phase 2: analysis + decisions D1–D10 |
| `turndet/data/` | metadata pull, cache build, splits (with assertions) |
| `train.py`, `configs/E*.yaml` | one run per rung; `E5_final.yaml` = D10 |
| `evaluate.py` | val-frozen threshold, slice reports, access logging |
| `scripts/official_test_report.py` | all models on the official set, one report |
| `scripts/record_eval.py`, `evaluate_own.py` | hand-recorded Hinglish set |
| `results/` | eval reports, `official_test_report.md`, `test_access.log` |
| `docs/PROJECT_COMPONENTS.md` | per-role presentation of this work |
