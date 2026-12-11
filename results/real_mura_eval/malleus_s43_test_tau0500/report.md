# MALLEUS-V2 evaluation report

## Overall

- **n**: 1338.0000
- **roc_auc**: 0.8642
- **pr_auc**: 0.8372
- **f1**: 0.6852
- **sensitivity**: 0.5547
- **specificity**: 0.9600
- **brier**: 0.1676
- **ece**: 0.1575
- **mce**: 0.2595

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 174 | 0.8757 | 0.7477 | 0.6154 | 0.9817 | 0.1468 | 0.1544 | False |
| anatomy | FINGER | 191 | 0.8552 | 0.5055 | 0.3538 | 0.9762 | 0.1745 | 0.1444 | False |
| anatomy | FOREARM | 90 | 0.9050 | 0.7059 | 0.6000 | 0.9500 | 0.1434 | 0.1508 | False |
| anatomy | HAND | 198 | 0.7570 | 0.3548 | 0.2157 | 1.0000 | 0.1882 | 0.1813 | False |
| anatomy | HUMERUS | 59 | 0.9294 | 0.8077 | 0.7778 | 0.8750 | 0.1455 | 0.2057 | False |
| anatomy | SHOULDER | 281 | 0.8170 | 0.6967 | 0.5944 | 0.8841 | 0.2093 | 0.1577 | False |
| anatomy | WRIST | 345 | 0.9111 | 0.7748 | 0.6565 | 0.9766 | 0.1386 | 0.1677 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
