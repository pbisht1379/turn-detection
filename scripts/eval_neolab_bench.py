#!/usr/bin/env python
"""Score our checkpoints on the SAME 500-clip English benchmark that
`dgorbatov-blackstar/neo-lab-smart-turn-english-10h` reports on.

That model cannot be executed here: its repo ships only a 22 KB linear head,
and the frozen backbone it needs (`neo-lab-whisper-qwen-10h` = Whisper-large-v3
-> projector -> Qwen3.6-27B) is a private repo that returns HTTP 401, and would
not fit on this GPU regardless. So instead of a head-to-head run we reproduce
its *evaluation set* exactly and put our numbers beside its published ones.

Their eval set, from `training_config.yaml` on the model repo:
    eval_dataset_id       pipecat-ai/smart-turn-data-v3.2-test @ 0500378e...
    eval_split            train
    language              eng
    include_synthetic     true
    max_eval_samples      500          -> first 500 rows in dataset order

The reconstruction is verified against their own reported confusion matrix:
    recall    0.8347107438 = 202/242   -> 242 positives
    precision 0.8145161290 = 202/248   -> 46 false positives
    accuracy  0.828        = 414/500   -> 258 negatives
so a slice with exactly 242/258 is their slice, not a lookalike.

    python scripts/eval_neolab_bench.py --build
    python scripts/eval_neolab_bench.py --ckpt runs/E5_multitask/best.pt
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from turndet.config import HF_TEST_REPO, MAX_SAMPLES, SAMPLE_RATE
from turndet.metrics import best_threshold, core_metrics, slice_report, to_markdown

REVISION = "0500378e8ed6d38e37b016e24d261e8e6c6a6859"
SPLIT_NAME = "neolab_eng500"
BENCH_DIR = "cache/neolab_eng500"
# their published confusion matrix, recovered from the reported rates
N_POS, N_NEG = 242, 258
NEOLAB = {"n": 500, "acc": 0.828, "bal_acc": 0.828208085079121,
          "precision": 0.8145161290322581, "recall": 0.8347107438016529,
          "roc_auc": 0.8973348709078101, "pr_auc": 0.8651715689249639}


def select_slice(meta_path: str) -> pd.DataFrame:
    meta = pd.read_parquet(meta_path)
    meta = meta.sort_values(["shard", "row_in_shard"]).reset_index(drop=True)
    eng = meta[meta.language == "eng"].reset_index(drop=True)
    sub = eng.head(500).copy()
    pos = int(sub.endpoint_bool.astype(bool).sum())
    if (pos, len(sub) - pos) != (N_POS, N_NEG):
        raise SystemExit(
            f"slice does not match the published confusion matrix: got "
            f"{pos}/{len(sub) - pos}, expected {N_POS}/{N_NEG}. Do not report "
            "these numbers as same-benchmark.")
    print(f"slice verified: {pos} positive / {len(sub) - pos} negative "
          "-> matches the neo-lab eval set")
    return sub


def build(meta_path: str, out_dir: str) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    sub = select_slice(meta_path)
    os.makedirs(out_dir, exist_ok=True)
    rows: list[dict] = []
    offset, n_fail = 0, 0

    with open(f"{out_dir}/wavs.i16", "wb") as out:
        for shard, part in sub.groupby("shard", sort=False):
            fname = "data/" + os.path.basename(shard)
            print(f"fetching {fname} ({len(part)} clips needed) ...")
            local = hf_hub_download(HF_TEST_REPO, fname, repo_type="dataset",
                                    revision=REVISION)
            want = part.set_index("row_in_shard")
            pf = pq.ParquetFile(local)
            base = 0
            for rg in range(pf.num_row_groups):
                n_rg = pf.metadata.row_group(rg).num_rows
                hits = sorted(r for r in want.index if base <= r < base + n_rg)
                if not hits:
                    base += n_rg
                    continue
                audio = pf.read_row_group(rg, columns=["audio"]).column(
                    "audio").to_pylist()
                for r in hits:
                    rec = audio[r - base]
                    try:
                        raw = rec["bytes"] if isinstance(rec, dict) else rec
                        wav, sr = sf.read(io.BytesIO(raw), dtype="float32",
                                          always_2d=True)
                        wav = wav.mean(axis=1)
                        if sr != SAMPLE_RATE:
                            import torchaudio
                            wav = torchaudio.functional.resample(
                                torch.from_numpy(wav), sr, SAMPLE_RATE).numpy()
                        wav = wav[-MAX_SAMPLES:]      # right-align, as in training
                        pcm = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
                    except Exception as e:
                        print(f"  decode fail row {r}: {e}")
                        n_fail += 1
                        continue
                    out.write(pcm.tobytes())
                    m = want.loc[r]
                    has_f = bool(pd.notna(m.midfiller) and pd.notna(m.endfiller))
                    rows.append(dict(
                        id=m.id, language=m.language,
                        endpoint_bool=bool(m.endpoint_bool),
                        midfiller=bool(m.midfiller) if has_f else False,
                        endfiller=bool(m.endfiller) if has_f else False,
                        has_filler=has_f, synthetic=bool(m.synthetic),
                        dataset=m.dataset, offset=offset, n_samples=len(pcm),
                        duration=len(pcm) / SAMPLE_RATE, split=SPLIT_NAME))
                    offset += len(pcm)
                base += n_rg

    idx = pd.DataFrame(rows)
    if n_fail or len(idx) != 500:
        raise SystemExit(f"built {len(idx)}/500 clips ({n_fail} failures) -- "
                         "the slice is no longer identical, refusing to write.")
    idx.to_parquet(f"{out_dir}/splits.parquet", index=False)
    print(f"cached {len(idx)} clips, mean {idx.duration.mean():.2f}s -> {out_dir}/")


def confusion(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = (p >= thr).astype(int)
    y = y.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "acc": (tp + tn) / len(y),
            "bal_acc": 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)),
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "fpr": fp / max(1, fp + tn)}


def run(ckpts: list[str], target_fnr: float, out: str, bench_dir: str) -> None:
    from evaluate import load_ckpt, predict

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    table: list[dict] = []
    details: dict[str, str] = {}

    for ck in ckpts:
        name = os.path.basename(os.path.dirname(ck))
        model, cfg = load_ckpt(ck, device)
        n_par = sum(p.numel() for p in model.parameters())

        # threshold tuned on OUR val split, never on the benchmark
        val = predict(model, cfg, "val", device)
        thr = best_threshold(val.y.values, val.p.values, target_fnr)

        bench_cfg = replace(cfg, cache_dir=bench_dir,
                            splits_file=f"{bench_dir}/splits.parquet")
        df = predict(model, bench_cfg, SPLIT_NAME, device)
        if len(df) != 500:
            raise SystemExit(f"{name}: scored {len(df)} clips, expected 500")

        y, p = df.y.values, df.p.values
        row: dict = {"model": name, "params_M": n_par / 1e6, "thr_tuned": thr}
        for tag, t in (("@0.5", 0.5), ("@tuned", thr)):
            c = confusion(y, p, t)
            for k in ("acc", "bal_acc", "precision", "recall", "fpr"):
                row[k + tag] = c[k]
            row["cm" + tag] = f"tp{c['tp']} fp{c['fp']} tn{c['tn']} fn{c['fn']}"
        m = core_metrics(y, p, thr)
        row["roc_auc"] = m["roc_auc"]
        row["pr_auc"] = m["pr_auc"]
        row["fpr@fnr5"] = m["fpr@fnr5"]
        table.append(row)
        details[name] = to_markdown(slice_report(df, thr))
        df.to_parquet(f"{out}/preds_{name}_{SPLIT_NAME}.parquet", index=False)
        print(f"{name}: acc@0.5 {row['acc@0.5']:.4f}  roc_auc {row['roc_auc']:.4f}")
        del model
        torch.cuda.empty_cache()

    t = pd.DataFrame(table)
    os.makedirs(out, exist_ok=True)
    t.to_json(f"{out}/neolab_bench.json", orient="records", indent=2)

    def fmt(cols: list[str]) -> str:
        r = t[["model"] + cols].copy()
        for c in cols:
            if r[c].dtype.kind == "f":
                r[c] = r[c].map(lambda v: f"{v:.4f}")
        return r.to_markdown(index=False)

    ref = pd.DataFrame([{
        "model": "neo-lab-smart-turn-english-10h (published, not re-run)",
        "params_M": float("nan"), "acc@0.5": NEOLAB["acc"],
        "bal_acc@0.5": NEOLAB["bal_acc"], "precision@0.5": NEOLAB["precision"],
        "recall@0.5": NEOLAB["recall"], "roc_auc": NEOLAB["roc_auc"],
        "pr_auc": NEOLAB["pr_auc"]}])
    cols = ["params_M", "acc@0.5", "bal_acc@0.5", "precision@0.5",
            "recall@0.5", "roc_auc", "pr_auc"]
    comb = pd.concat([ref, t[["model"] + cols]], ignore_index=True)
    for c in cols:
        comb[c] = comb[c].map(lambda v: "-" if pd.isna(v) else f"{v:.4f}")

    md = [
        "# Same-benchmark comparison vs `neo-lab-smart-turn-english-10h`",
        "",
        "The neo-lab model could **not** be executed here: its repo ships only",
        "the 22 KB linear head, and the frozen backbone it needs",
        "(`neo-lab-whisper-qwen-10h` = Whisper-large-v3 -> projector ->",
        "Qwen3.6-27B) is private (HTTP 401) and would not fit on this GPU.",
        "So this table reproduces **its evaluation set** and places our numbers",
        "beside its published ones. Their row is quoted from their model card,",
        "not re-measured.",
        "",
        f"Eval set: `{HF_TEST_REPO}` @ `{REVISION[:8]}`, English, first 500 rows",
        "in dataset order. Verified against their reported confusion matrix",
        f"({N_POS} positive / {N_NEG} negative, tp202 fp46 tn212 fn40).",
        "",
        "This is a held-out repo: our models trained on",
        "`smart-turn-data-v3.2-train`, so none of these 500 clips were seen in",
        "training by either side.",
        "",
        "Our thresholds are tuned on our own `val` split at FNR<=5% and applied",
        "unchanged here. The `@0.5` block is the like-for-like comparison, since",
        "their reported precision/recall are at the default 0.5. `roc_auc` and",
        "`pr_auc` are threshold-free and are the cleanest single comparison.",
        "",
        "## Headline (threshold 0.5, as reported by neo-lab)",
        "",
        comb.to_markdown(index=False),
        "",
        "## Our operating point (threshold tuned on val at FNR<=5%)",
        "",
        fmt(["thr_tuned", "acc@tuned", "fpr@tuned", "recall@tuned",
             "fpr@fnr5", "cm@tuned"]),
        "",
    ]
    for name, d in details.items():
        md += [f"## Slices - {name}", "", d, ""]

    path = f"{out}/neolab_bench.md"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print(f"\n-> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="cache/metadata_test.parquet")
    ap.add_argument("--bench-dir", default=BENCH_DIR)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--ckpt", nargs="*", default=[])
    ap.add_argument("--target-fnr", type=float, default=0.05)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.build or not os.path.exists(f"{a.bench_dir}/splits.parquet"):
        build(a.meta, a.bench_dir)
    if a.ckpt:
        os.makedirs(a.out, exist_ok=True)
        run(a.ckpt, a.target_fnr, a.out, a.bench_dir)


if __name__ == "__main__":
    main()
