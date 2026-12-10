# E5_multitask — split `test_real_unseen`

Threshold **0.432** (tuned on val at FNR<=5%, not on this split).

**0.9106 accuracy** · FPR 0.0364 · FNR 0.1405 · PR-AUC 0.9771

| slice              |    n |    acc |    fpr |    fnr |   fpr@fnr5 |   roc_auc |   pr_auc |
|:-------------------|-----:|-------:|-------:|-------:|-----------:|----------:|---------:|
| ALL                | 4206 | 0.9106 | 0.0364 | 0.1405 |     0.0742 |    0.9804 |   0.9771 |
| real audio only    | 4206 | 0.9106 | 0.0364 | 0.1405 |     0.0742 |    0.9804 |   0.9771 |
| filler unannotated | 4206 | 0.9106 | 0.0364 | 0.1405 |     0.0742 |    0.9804 |   0.9771 |
| lang=eng           | 4206 | 0.9106 | 0.0364 | 0.1405 |     0.0742 |    0.9804 |   0.9771 |
