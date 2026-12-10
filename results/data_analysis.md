# Data analysis — how the recon decided the data pipeline

This is the working document that sits between `results/data_recon.md` (raw
counts) and the code in `turndet/data/`. The recon says *what is in the
dataset*; this file says *what we did about it and why*, including the parts we
got wrong.

Every number below is reproducible:

```powershell
python -m turndet.data.metadata          # -> results/data_recon.md
python -m turndet.data.build_cache --target 120000
python -m turndet.data.splits
```

Source: `pipecat-ai/smart-turn-data-v3.2-train`, 270,946 clips, 23 languages,
12 source corpora.

---

## 0. The question we were actually asking

Before touching the audio we wanted the metadata to answer four things, because
each one changes the pipeline in a way that is expensive to undo later:

1. How much of this is TTS? (decides whether "accuracy" means anything)
2. How much Hindi is real? (decides whether the headline claim is provable)
3. Is the label recoverable from something trivial like clip length? (decides
   whether we need a baseline to keep ourselves honest)
4. Are the auxiliary columns actually independent of the main label? (decides
   whether multi-task is a real idea or a disguised label leak)

Parquet is columnar, so `turndet/data/metadata.py` pulls the 7 non-audio
columns across all shards in a few MB rather than downloading 41 GB to count
rows. That is the only reason this analysis happened before training instead of
after.

---

## 1. 82.4% of the dataset is synthetic

| | n | share |
|---|---:|---:|
| synthetic (TTS) | 223,343 | 82.4% |
| real audio | 47,603 | 17.6% |

**Decision: never report a single blended accuracy.** `turndet/metrics.py::slice_report`
always breaks out `real audio only` and `synthetic only`.

The reasoning is uncomfortable but simple: a TTS engine produces the same
end-of-utterance prosody every time. A model can learn "this is Chirp3's
falling contour" and score 95% while being useless on a phone call. Training on
TTS is fine — there is no alternative at this scale — but *evaluating* on TTS
and quoting that number is self-deception. So the real-audio row is the one we
look at first, and it is always smaller and always worse.

Sanity check from the eventual results: E5 scores 0.9247 on synthetic and
0.9572 on real. Better on real, which is the opposite of what we feared —
because the real corpora here (`liva_1`, `midcentury_1`) are clean read speech,
not phone audio. So "real" is not the same as "hard". Worth saying out loud,
because it means the real-audio slice is *not* a proxy for deployment either.

---

## 2. There is zero real Hindi audio. None.

```
hin rows            12,006
hin & synthetic     12,006   (100%, all from chirp3_1)
hin & real               0
```

This is the single most consequential finding in the recon, and it invalidated
a design decision we had already written down.

The original plan reserved "all Hindi real (non-synthetic) audio" as a final
holdout called `test_hin_real`, described in the README as "the number the
project actually cares about". That split **selects zero rows**. It is not a
small holdout with a wide confidence interval — it is an empty set. The code in
`turndet/data/splits.py` still contains it:

```python
hin_real = df.index[(df.language == "hin") & (~df.synthetic)]
df.loc[hin_real, "split"] = "test_hin_real"     # matches nothing
```

and `cache/splits.parquet` accordingly contains only `train`, `test`, `val`.
Nothing crashed. Nothing warned. The holdout just quietly did not exist, and if
we had not counted first we would have run `evaluate.py --split test_hin_real`
at the end of the project and got "split is empty" on the day of the writeup.

**Decisions that follow:**

- Every Hindi number in this repo is **TTS-Hindi accuracy**. We label it that
  way rather than letting "acc_hin" imply something it does not.
- A real-Hinglish claim cannot be made from this dataset at all. The only
  honest fix is a hand-recorded eval set — which is why that is listed as the
  single highest-value missing piece in the README's "what I'd do with another
  week", and not as a stretch goal.
- The empty-split trap generalises: any split rule that can silently select
  zero rows should assert on its own size. We did not do this, and should.

---

## 3. NULL filler annotations, and the `bool(NaN)` trap

55,881 of 270,946 rows (20.6%) have `midfiller`/`endfiller` = NULL. That is
missing annotation, not `False` — whole source corpora never carried the field:

| corpus | unannotated | real audio |
|---|---:|---:|
| liva_1 | 30,922 | 30,922 |
| midcentury_1 | 8,489 | 8,489 |
| mundo_1 | 3,986 | 3,986 |
| human_5 | 3,527 | 3,527 |
| rime_2 | 3,505 | 0 |
| orpheus_* | 4,773 | 0 |
| human_convcollector_1 | 679 | 679 |

**All 47,603 real-audio rows are unannotated. 100% of them.**

The trap: `bool(float('nan'))` is `True` in Python. The original cache builder
did

```python
midfiller=bool(m.midfiller), endfiller=bool(m.endfiller)
```

which would have stamped **every real-audio clip as both a midfiller and an
endfiller clip**. Since `endfiller=True` deterministically implies incomplete
(see §4), that mislabels 47.6k clips in exactly the direction that teaches the
aux head the wrong thing, and it does so silently — no exception, no NaN in the
loss, just a quietly poisoned auxiliary signal.

**Decision: carry the missingness explicitly, all the way through.**

- `turndet/data/build_cache.py` writes a `has_filler` boolean per row and
  zeroes the filler flags where it is False.
- `turndet/data/dataset.py` emits `filler_mask` alongside the aux targets.
- `train.py` uses `masked_bce`, so unannotated clips contribute to the main
  endpoint loss and contribute *nothing* to the aux heads.
- `turndet/metrics.py` reports `filler unannotated` as its own slice instead of
  folding it into `endfiller=False`.

The last one matters more than it looks. Without it, the `endfiller=False`
slice would be 80% real audio wearing a label it never had, and the number
would look great for the wrong reason.

In our 120k subset: 70,465 annotated, 49,535 unannotated. So ~41% of every
training batch is masked out of the aux loss. The multi-task head is learning
from less than half the data — a real cost, and the reason `aux_weight` is 0.3
rather than something larger.

---

## 4. `endfiller=True` implies incomplete, deterministically

| slice | n | P(complete) |
|---|---:|---:|
| endfiller = True | 72,052 | **0.0000** |
| endfiller = False | 143,013 | 0.7459 |
| midfiller = True | 112,195 | 0.4809 |
| midfiller = False | 102,870 | 0.5126 |

Not "mostly incomplete". Exactly zero out of 72,052.

This is the finding that changed how we read our own results, and it cuts two
ways.

**First: the endfiller slice is single-class, so its "accuracy" is not
accuracy.** Look at our own eval output for E5 on `test`:

```
| endfiller=True | 1821 | acc 0.9857 | fpr 0.0143 | fnr - |
```

The FNR column is a dash because there are no positives to miss. `acc = 1 − FPR`
by construction. So this number should be read as **"the model interrupts a
speaker who paused after a filler 1.43% of the time"** — which is exactly the
quantity this project exists to minimise, and a genuinely good result. But
calling it `acc_endfiller` in the ablation table invites a comparison against
other accuracy columns that is not meaningful. It should be reported as an
interruption rate, lower-is-better.

**Second: the aux endfiller head partially duplicates the main label.** If
`endfiller ⇒ ¬complete` holds without exception, then a head predicting
`endfiller` is predicting a subset of the main task, not an independent
phonetic property. The multi-task story — "force the encoder to represent
filler phonetics instead of collapsing into a falling-pitch shortcut" — is
weaker than it first sounds for that head specifically.

The `midfiller` head is the clean one: 48.1% vs 51.3% complete means knowing
`midfiller` tells you almost nothing about the label marginally, so a head that
predicts it must be learning something about the audio rather than re-deriving
`y`. **Decision: keep both heads (the ablation is the point), but attribute any
E5 gain to midfiller, and state in the limitations that the dataset contains no
counterexample to "trailing filler ⇒ not done" — so the model can lean on that
shortcut and this data can never punish it.**

That last sentence is the honest limitation. A real user who says
*"matlab — haan, theek hai"* ends on a filler-adjacent word and *is* done. This
dataset has no such clip.

---

## 5. The label is not recoverable from clip length

We checked this because the whole premise of the project is "replace the fixed
silence timeout with something that listens", and if clip duration alone
predicted the label, the dataset would be measuring timeouts again.

```
complete   mean duration 6.33 s
incomplete mean duration 6.35 s
ROC-AUC of duration alone: 0.5002
```

Chance. Exactly chance. **Decision: keep the E0 silence/energy logistic
regression baseline.** It is not a throwaway rung on the ladder — it is the
control that proves the neural models learned acoustics and not bookkeeping. If
E2 does not clearly beat E0, we have reinvented the timeout with extra steps.

Related: 43% of clips hit the 8 s cap. That is a lot of truncation, but it is
truncation from the *front* (§7), so it removes context the model never had a
strong claim to anyway.

Also worth noting: the dataset is already 49.6% complete. We did not need to
fix a class imbalance, which means the 50/50 rebalancing in the Indic sampler
is doing almost nothing on the class axis and everything on the language axis.

---

## 6. One corpus is over half the data

| corpus | n | share | synthetic |
|---|---:|---:|---|
| chirp3_1 | 146,627 | 54.1% | 100% |
| chirp3_2 | 67,646 | 25.0% | 100% |
| liva_1 | 30,922 | 11.4% | 0% |
| everything else | 25,751 | 9.5% | mixed |

Two Chirp3 corpora are 79% of the dataset, and `chirp3_1` is the *only* source
of Hindi. So "Hindi" here means "one TTS engine's Hindi voices".

**Decision: stratify every sampling operation by `(dataset, language, label)`,
never by row.** This appears in two places:

- `build_cache.py::select_subset` allocates the discretionary portion of the
  subset proportionally across those groups, so no single source dominates.
- `splits.py::make_splits` draws test and val within those same groups.

Without this, a random 8% test split would be ~79% Chirp3 and the reported
number would mostly describe one TTS vendor.

---

## 7. Subset selection: 270,946 → 120,000

Full dataset is 41.4 GB. On a 4060 laptop we picked 120k clips (211 hours,
mean 6.34 s). The selection is a strict priority order, not a random sample:

```
1. every Indic-language row       26,427   (kept 100%)
2. every real (non-synthetic) row 47,603   (kept 100%)
3. stratified fill of the rest    45,970
```

The effect on composition:

| | full | our subset |
|---|---:|---:|
| synthetic share | 82.4% | **60.3%** |
| Hindi share | 4.4% | **10.0%** |
| real audio | 47,603 | 47,603 (all of it) |

**Why this order.** The two scarce resources are real audio and Indic audio,
and neither can be recovered later — if we sample them away at cache-build
time, no amount of clever training gets them back. Generic Chirp3 English, by
contrast, is abundant and interchangeable; dropping 60% of it costs almost
nothing. So the rule is "take all of what is scarce, sample what is plentiful".

This is deliberately a biased sample, and it is the right bias for this project
but the wrong one for a general benchmark. Anyone quoting our numbers as
smart-turn-v3.2 numbers would be wrong; the composition is not the same
dataset.

**Storage decisions**, both driven by the same constraint (disk on a laptop,
augmentation quality):

- **Raw int16 waveforms in one flat file + offset index**, not mels. Mels would
  be smaller but would lock out waveform-level augmentation — speed perturb,
  telephony band-limiting, reverb — which is the highest-value augmentation for
  prosody. A 4060 computes a batch of log-mels in well under a millisecond, so
  computing them inside the training step is free.
- **Variable-length storage**, not padded to 8 s. Mean duration is 6.34 s, so
  fixed padding would waste ~21% of the file, and 43% of clips need no padding
  at all.

---

## 8. Right-alignment: the one thing that silently destroys everything

The endpoint is at the **end** of the clip. Clips longer than 8 s must keep the
**last** 8 s; clips shorter must be **left**-padded.

Get this backwards and the model trains fine, the loss goes down, and accuracy
lands somewhere plausible — because there is still signal in the middle of a
clip — while the single most informative region, the final 200 ms before the
pause, has been thrown away or shifted off the end. No error, just a worse
number that looks like a modelling problem.

**Decision: it lives in exactly one function** (`turndet/audio.py::right_align`),
is applied identically in `build_cache.py` (`wav[-MAX_SAMPLES:]`), the dataset,
and `inference.py`, and is asserted directly in `scripts/smoke_test.py`. Three
copies of this logic would eventually become two conventions.

---

## 9. Splits: what we did, and where it is weak

Current output of `turndet/data/splits.py`:

| split | n | P(complete) |
|---|---:|---:|
| train | 103,775 | 0.4959 |
| test | 9,602 | 0.4959 |
| val | 6,623 | 0.4955 |

Test is 39.7% real audio and 58.7% filler-annotated, so both the slices we care
about are populated. Label balance is even across splits to four decimals,
which is what the group stratification is for.

**Two weaknesses, stated plainly:**

1. **No source corpus is fully held out.** All 12 corpora appear in train,
   test *and* val. The split is group-*stratified*, not group-*separated*. It
   controls composition but does not test generalisation to an unseen recording
   chain or an unseen TTS voice — which is the failure mode that actually bites
   in deployment. `make_splits` accepts `--holdout-sources` for exactly this
   and we ran it with the default (empty). The fix is to hold out two small
   real **English** corpora entirely — `human_5` (3,527) and
   `human_convcollector_1` (679) — keeping `liva_1` trainable since it is
   two-thirds of all real audio. Not `mundo_1`: it is the only real Spanish in
   the dataset, so holding it out removes a whole language's real audio from
   training and the split would measure a language shift, not an unseen
   recording chain. See `notebooks/metadata_analysis.ipynb` §6 and Decisions.
2. **`test_hin_real` selects zero rows** (§2), so the Hindi holdout we designed
   does not exist. Hindi currently appears in `test` only as part of the general
   stratified draw, which is fine but is not the dedicated, touched-once holdout
   the README describes.

Both are fixable in `splits.py` without rebuilding the cache. Neither is fixed
in the numbers currently reported, so the numbers should be read with that
caveat attached.

---

## 10. What the recon changed, in one table

| finding | evidence | what it changed in the code |
|---|---|---|
| 82.4% synthetic | recon | `slice_report` always splits real / synthetic |
| 0 real Hindi | 12,006 hin, all TTS | `test_hin_real` is dead; Hindi claims relabelled TTS-Hindi; hand-recorded eval becomes the only honest path |
| 20.6% NULL fillers, 100% of real audio | recon | `has_filler` column, `filler_mask`, `masked_bce`, dedicated unannotated slice |
| `endfiller ⇒ incomplete`, 0/72,052 | recon | endfiller slice reported as interruption rate; multi-task credit attributed to midfiller; leak-shortcut named in limitations |
| duration AUC 0.5002 | computed here | E0 baseline kept as a control, not a formality |
| chirp3_1 = 54% of data, sole Hindi source | recon | `(dataset, language, label)` stratification in both subset selection and splits |
| real + Indic are the scarce resources | recon | priority-ordered subset: keep 100% of both, sample the rest |

---

## 11. What I would do differently

- **Assert on split sizes.** Any split rule that can match zero rows should
  fail loudly at build time. `test_hin_real` cost us a design assumption for
  four days because nothing complained.
- **Hold out whole corpora**, per §9.1. It is a two-line change and it converts
  the test set from "same distribution, different rows" into an actual
  generalisation test.
- **Record the Hinglish eval set earlier, not last.** Once §2 was known, the
  project's headline claim became unprovable from this dataset. That should
  have triggered the recording session immediately rather than being deferred
  to future work — ~50 hand-recorded clips is an afternoon, and it is the only
  number in the project that would measure the actual thesis.
- **Report `fpr_endfiller`, not `acc_endfiller`.** Same number, honest framing.
