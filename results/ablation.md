# Ablation — split `test`

`fpr_endfiller` = how often the model interrupts a speaker who paused right after a filler (every endfiller clip is incomplete by construction). Lower is better; it is the number this project is really about.

| run                 | arch    |    acc |   acc_real |   acc_hin_tts |   fpr_endfiller |   FPR@FNR5 |   PR-AUC |    thr |
|:--------------------|:--------|-------:|-----------:|--------------:|----------------:|-----------:|---------:|-------:|
| E2_whisper_finetune | whisper | 0.9279 |     0.9548 |        0.924  |          0.0247 |     0.0958 |   0.974  | 0.2318 |
| E5_multitask        | whisper | 0.9342 |     0.9562 |        0.9375 |          0.0148 |     0.0811 |   0.976  | 0.4317 |
| E6_tiny_convgru     | convgru | 0.8243 |     0.8292 |        0.8456 |          0.1278 |     0.2914 |   0.9055 | 0.2557 |
