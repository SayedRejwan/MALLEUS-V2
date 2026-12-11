# MALLEUS-V2 evaluation report

## Overall

- **n**: 1338.0000
- **roc_auc**: 0.8642
- **pr_auc**: 0.8372
- **f1**: 0.5989
- **sensitivity**: 0.4375
- **specificity**: 0.9855
- **brier**: 0.1676
- **ece**: 0.1575
- **mce**: 0.2595

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 174 | 0.8757 | 0.7429 | 0.6000 | 0.9908 | 0.1468 | 0.1544 | False |
| anatomy | FINGER | 191 | 0.8552 | 0.3704 | 0.2308 | 0.9921 | 0.1745 | 0.1444 | False |
| anatomy | FOREARM | 90 | 0.9050 | 0.6667 | 0.5333 | 0.9667 | 0.1434 | 0.1508 | False |
| anatomy | HAND | 198 | 0.7570 | 0.1786 | 0.0980 | 1.0000 | 0.1882 | 0.1813 | False |
| anatomy | HUMERUS | 59 | 0.9294 | 0.8571 | 0.7778 | 0.9688 | 0.1455 | 0.2057 | False |
| anatomy | SHOULDER | 281 | 0.8170 | 0.5419 | 0.3846 | 0.9638 | 0.2093 | 0.1577 | False |
| anatomy | WRIST | 345 | 0.9111 | 0.7087 | 0.5573 | 0.9907 | 0.1386 | 0.1677 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
