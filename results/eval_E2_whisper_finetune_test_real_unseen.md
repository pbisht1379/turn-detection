# E2_whisper_finetune — split `test_real_unseen`

Threshold **0.232** (tuned on val at FNR<=5%, not on this split).

**0.9272 accuracy** · FPR 0.0582 · FNR 0.0868 · PR-AUC 0.9720

| slice              |    n |    acc |    fpr |    fnr |   fpr@fnr5 |   roc_auc |   pr_auc |
|:-------------------|-----:|-------:|-------:|-------:|-----------:|----------:|---------:|
| ALL                | 4206 | 0.9272 | 0.0582 | 0.0868 |     0.0858 |    0.9791 |    0.972 |
| real audio only    | 4206 | 0.9272 | 0.0582 | 0.0868 |     0.0858 |    0.9791 |    0.972 |
| filler unannotated | 4206 | 0.9272 | 0.0582 | 0.0868 |     0.0858 |    0.9791 |    0.972 |
| lang=eng           | 4206 | 0.9272 | 0.0582 | 0.0868 |     0.0858 |    0.9791 |    0.972 |
