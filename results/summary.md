Mean ± standard deviation over runs (n = number of runs).

### Context window (broad classes, test fold 0, 3 seeds)

| context | n | accuracy | balanced acc. | macro-F1 | majority baseline acc. |
|---|---|---|---|---|---|
| 0 | 3 | 0.739 ± 0.004 | 0.619 ± 0.004 | 0.620 ± 0.004 | 0.418 ± 0.000 |
| 2 | 3 | 0.806 ± 0.002 | 0.716 ± 0.004 | 0.724 ± 0.003 | 0.418 ± 0.000 |
| 5 | 3 | 0.828 ± 0.001 | 0.745 ± 0.002 | 0.760 ± 0.002 | 0.418 ± 0.000 |
| 10 | 3 | 0.837 ± 0.006 | 0.763 ± 0.014 | 0.779 ± 0.012 | 0.418 ± 0.000 |

### Tasks (context ±5, 4-fold speaker cross-validation)

| task | n | accuracy | balanced acc. | macro-F1 | majority baseline acc. |
|---|---|---|---|---|---|
| phoneme | 4 | 0.638 ± 0.044 | 0.589 ± 0.057 | 0.597 ± 0.053 | 0.103 ± 0.005 |
| broad | 4 | 0.839 ± 0.013 | 0.767 ± 0.015 | 0.776 ± 0.018 | 0.427 ± 0.009 |
| vowel-consonant | 4 | 0.893 ± 0.009 | 0.890 ± 0.009 | 0.890 ± 0.008 | 0.573 ± 0.009 |
| fricative-plosive | 4 | 0.942 ± 0.006 | 0.941 ± 0.006 | 0.941 ± 0.006 | 0.541 ± 0.012 |

### Class weighting (41 phonemes, context ±5, test fold 0, 3 seeds)

| weighted | n | accuracy | balanced acc. | macro-F1 | majority baseline acc. |
|---|---|---|---|---|---|
| False | 3 | 0.593 ± 0.002 | 0.520 ± 0.004 | 0.541 ± 0.003 | 0.102 ± 0.000 |
| True | 3 | 0.554 ± 0.006 | 0.551 ± 0.010 | 0.518 ± 0.009 | 0.102 ± 0.000 |

### Random frame split (1 seed) vs. speaker split (3 seeds), broad classes

| split / context | n | accuracy | balanced acc. | macro-F1 | majority baseline acc. |
|---|---|---|---|---|---|
| frame / 0 | 1 | 0.812 | 0.710 | 0.727 | 0.429 |
| frame / 5 | 1 | 0.888 | 0.846 | 0.857 | 0.429 |
| speaker / 0 | 3 | 0.739 ± 0.004 | 0.619 ± 0.004 | 0.620 ± 0.004 | 0.418 ± 0.000 |
| speaker / 5 | 3 | 0.828 ± 0.001 | 0.745 ± 0.002 | 0.760 ± 0.002 | 0.418 ± 0.000 |

### Broad classes + pause (model for applications)

| task | n | accuracy | balanced acc. | macro-F1 | majority baseline acc. |
|---|---|---|---|---|---|
| broad | 1 | 0.851 | 0.751 | 0.767 | 0.328 |
