# E6_tiny_convgru — split `test_real_unseen`

Threshold **0.256** (tuned on val at FNR<=5%, not on this split).

**0.8395 accuracy** · FPR 0.2138 · FNR 0.1092 · PR-AUC 0.8812

| slice              |    n |    acc |    fpr |    fnr |   fpr@fnr5 |   roc_auc |   pr_auc |
|:-------------------|-----:|-------:|-------:|-------:|-----------:|----------:|---------:|
| ALL                | 4206 | 0.8395 | 0.2138 | 0.1092 |     0.2942 |    0.9059 |   0.8812 |
| real audio only    | 4206 | 0.8395 | 0.2138 | 0.1092 |     0.2942 |    0.9059 |   0.8812 |
| filler unannotated | 4206 | 0.8395 | 0.2138 | 0.1092 |     0.2942 |    0.9059 |   0.8812 |
| lang=eng           | 4206 | 0.8395 | 0.2138 | 0.1092 |     0.2942 |    0.9059 |   0.8812 |
