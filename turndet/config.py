"""Global constants. Everything downstream imports from here so train/eval/export
and the live demo can never drift apart on feature settings."""

from dataclasses import dataclass, field

# ---- audio / feature front-end (Whisper-compatible) -------------------------
SAMPLE_RATE = 16_000
MAX_SECONDS = 8.0
MAX_SAMPLES = int(SAMPLE_RATE * MAX_SECONDS)      # 128000
N_MELS = 80
N_FFT = 400                                        # 25 ms window
HOP_LENGTH = 160                                   # 10 ms hop
N_FRAMES = MAX_SAMPLES // HOP_LENGTH               # 800 mel frames
ENCODER_POSITIONS = N_FRAMES // 2                  # 400 after conv stride-2

# ---- labels ------------------------------------------------------------------
# endpoint_bool == True  -> turn COMPLETE  -> agent should respond
# endpoint_bool == False -> turn INCOMPLETE -> keep listening
LABEL_COL = "endpoint_bool"
AUX_COLS = ("midfiller", "endfiller")
# `midfiller`/`endfiller` are NULL for whole source corpora (every real-audio
# row, among others). Null means "never annotated", NOT "False", so the cache
# carries an explicit per-row mask and the aux loss is only applied where it
# is True. See turndet/data/metadata.py:tri_state.
HAS_FILLER_COL = "has_filler"
META_COLS = ("id", "language", "endpoint_bool", "midfiller", "endfiller",
             "synthetic", "dataset")

HF_TRAIN_REPO = "pipecat-ai/smart-turn-data-v3.2-train"
HF_TEST_REPO = "pipecat-ai/smart-turn-data-v3.2-test"

# Indic languages we up-weight. ISO-639-3 codes as used by the dataset.
INDIC_LANGS = ("hin", "mar", "ben", "tam", "tel", "guj", "kan", "mal", "pan", "urd")
PRIMARY_LANG = "hin"


@dataclass
class TrainConfig:
    name: str = "E2_whisper_finetune"
    arch: str = "whisper"                 # "whisper" | "convgru"
    pretrained: str = "openai/whisper-tiny"
    from_scratch: bool = False            # random-init the encoder (ablation)
    freeze_encoder: bool = False
    width: int = 128                      # channel width for arch="convgru"

    cache_dir: str = "cache"
    splits_file: str = "cache/splits.parquet"

    epochs: int = 6
    batch_size: int = 32
    grad_accum: int = 1
    lr: float = 1e-4
    encoder_lr: float = 2e-5              # discriminative LR for the encoder
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    label_smoothing: float = 0.0

    # multi-task
    multitask: bool = False
    aux_weight: float = 0.3

    # sampling / augmentation
    indic_oversample: float = 1.0         # >1 up-weights Indic languages
    augment: bool = False
    specaug: bool = False
    spec_time_masks: int = 2
    spec_time_width: int = 40
    spec_freq_masks: int = 2
    spec_freq_width: int = 8

    seed: int = 1337
    # Windows/macOS spawn workers instead of forking, so each one re-imports
    # torch (~2 s). 4 is usually the sweet spot there; Linux can take 8.
    num_workers: int = 4
    amp_dtype: str = "bf16"               # "bf16" | "fp16" | "off"
    wandb_project: str = ""               # empty disables wandb
    out_dir: str = "runs"
    max_train_samples: int = 0            # 0 = all
    eval_every: int = 1
    # Which splits feed the gradient. "train" for every ablation rung. The
    # final model (D10) uses "train,test,test_hin" once ranking is done; val
    # stays out for threshold/selection and test_real_unseen stays sealed.
    train_splits: str = "train"
