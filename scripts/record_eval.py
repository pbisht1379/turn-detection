#!/usr/bin/env python
"""Record a personal Hinglish eval set — the dataset has ZERO real Hindi audio,
so this is the only way to measure the thing the project is actually about.

  pip install sounddevice
  python scripts/record_eval.py                 # guided session, ~20 minutes
  python scripts/record_eval.py --list          # just print the script

For each prompt: press Enter, speak it naturally, and STOP when the prompt
says stop. Recording ends automatically after ~1 s of silence (or press Ctrl+C
to discard and redo). Files land in eval_hinglish/ with a labels.csv that
evaluate_own.py consumes:

  python scripts/evaluate_own.py --ckpt runs/E5_multitask/best.pt
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from turndet.config import SAMPLE_RATE  # noqa: E402

# (text, label, category)  label: 1 = complete, 0 = incomplete
# Speak naturally — the point is YOUR prosody, not acting.
PROMPTS = [
    # -------- complete: plain statements (speak, then just stop) -----------
    ("mera naam se booking hai", 1, "complete_statement"),
    ("haan theek hai, done", 1, "complete_statement"),
    ("mujhe kal subah ka slot chahiye", 1, "complete_statement"),
    ("bas itna hi tha", 1, "complete_statement"),
    ("I think that should work for me", 1, "complete_statement"),
    ("order cancel kar do please", 1, "complete_statement"),
    # -------- complete: rising tag questions (the tricky complete case) ----
    ("aap samajh gaye na?", 1, "complete_tag_question"),
    ("delivery free hai, right?", 1, "complete_tag_question"),
    ("theek hai?", 1, "complete_tag_question"),
    ("kal tak ho jayega na?", 1, "complete_tag_question"),
    # -------- incomplete: end with a filler and STOP mid-thought -----------
    ("mujhe woh chahiye jo... matlab...", 0, "incomplete_endfiller"),
    ("main keh raha tha ki... yaani...", 0, "incomplete_endfiller"),
    ("so basically I wanted to... umm...", 0, "incomplete_endfiller"),
    ("uska naam kya tha... woh...", 0, "incomplete_endfiller"),
    ("ek minute... aa...", 0, "incomplete_endfiller"),
    # -------- incomplete: thinking pause, NO filler, just stop mid-sentence -
    ("mera account number hai char paanch", 0, "incomplete_pause"),
    ("address hai house number two twenty", 0, "incomplete_pause"),
    ("I need to book a ticket from Delhi to", 0, "incomplete_pause"),
    ("uska total hota hai around", 0, "incomplete_pause"),
    ("meeting rakhi hai... Thursday ko... around", 0, "incomplete_pause"),
    # -------- incomplete: elongation ---------------------------------------
    ("mujheee...", 0, "incomplete_elongation"),
    ("toooh... hum log", 0, "incomplete_elongation"),
    ("actuallyyy...", 0, "incomplete_elongation"),
    # -------- complete but filler-adjacent (does the model over-trigger the
    #          other way? filler words used as a real answer) ---------------
    ("matlab clear hai ab", 1, "complete_with_filler_word"),
    ("haan woh wala", 1, "complete_with_filler_word"),
]

# Two passes so each item is spoken twice — small set, more stable numbers.
N_PASSES = 2


def record_until_silence(sd, max_s: float = 8.0, sil_s: float = 1.0):
    import numpy as np
    frames, quiet, thresh = [], 0, 0.01
    block = int(0.1 * SAMPLE_RATE)
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as st:
        for _ in range(int(max_s / 0.1)):
            buf, _ = st.read(block)
            frames.append(buf[:, 0].copy())
            rms = float((buf ** 2).mean() ** 0.5)
            quiet = quiet + 1 if rms < thresh else 0
            if quiet >= int(sil_s / 0.1) and len(frames) > quiet:
                break
    return np.concatenate(frames) if frames else np.zeros(1, dtype="float32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval_hinglish")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for t, y, c in PROMPTS:
            print(f"[{'COMPLETE  ' if y else 'INCOMPLETE'}] ({c})  {t}")
        return

    try:
        import sounddevice as sd
    except ImportError:
        raise SystemExit("pip install sounddevice")
    import soundfile as sf

    os.makedirs(a.out, exist_ok=True)
    labels_path = os.path.join(a.out, "labels.csv")
    done = set()
    if os.path.exists(labels_path):
        with open(labels_path, newline="", encoding="utf8") as fh:
            done = {r["file"] for r in csv.DictReader(fh)}
        print(f"resuming: {len(done)} clips already recorded")

    mode = "a" if done else "w"
    with open(labels_path, mode, newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        if mode == "w":
            w.writerow(["file", "label", "category", "text"])
        total = len(PROMPTS) * N_PASSES
        i = 0
        for p in range(N_PASSES):
            for j, (text, y, cat) in enumerate(PROMPTS):
                i += 1
                fname = f"{cat}_{j:02d}_take{p}.wav"
                if fname in done:
                    continue
                print(f"\n[{i}/{total}] {'COMPLETE — finish and stop' if y else 'INCOMPLETE — stop mid-thought'}")
                print(f'    say: "{text}"')
                input("    Enter to record... ")
                while True:
                    try:
                        wav = record_until_silence(sd)
                    except KeyboardInterrupt:
                        print("    discarded, again:")
                        continue
                    dur = len(wav) / SAMPLE_RATE
                    if dur < 0.4:
                        print("    too short, again:")
                        continue
                    break
                sf.write(os.path.join(a.out, fname), wav, SAMPLE_RATE)
                w.writerow([fname, y, cat, text])
                fh.flush()
                print(f"    saved {fname} ({dur:.1f}s)")
    print(f"\ndone -> {a.out}/  ({labels_path})")
    print("score it:  python scripts/evaluate_own.py --ckpt runs/E5_multitask/best.pt")


if __name__ == "__main__":
    main()
