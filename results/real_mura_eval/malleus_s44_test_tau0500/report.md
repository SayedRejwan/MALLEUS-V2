# MALLEUS-V2 evaluation report

## Overall

- **n**: 1338.0000
- **roc_auc**: 0.8546
- **pr_auc**: 0.8267
- **f1**: 0.6929
- **sensitivity**: 0.5840
- **specificity**: 0.9370
- **brier**: 0.1719
- **ece**: 0.1641
- **mce**: 0.2769

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 174 | 0.8673 | 0.7339 | 0.6154 | 0.9633 | 0.1640 | 0.1885 | False |
| anatomy | FINGER | 191 | 0.8302 | 0.5981 | 0.4923 | 0.9206 | 0.1765 | 0.1371 | False |
| anatomy | FOREARM | 90 | 0.8817 | 0.6667 | 0.5333 | 0.9667 | 0.1482 | 0.1748 | False |
| anatomy | HAND | 198 | 0.7234 | 0.2000 | 0.1176 | 0.9796 | 0.1898 | 0.1451 | False |
| anatomy | HUMERUS | 59 | 0.9456 | 0.8235 | 0.7778 | 0.9062 | 0.1387 | 0.1955 | False |
| anatomy | SHOULDER | 281 | 0.8240 | 0.7323 | 0.6503 | 0.8696 | 0.1989 | 0.1575 | False |
| anatomy | WRIST | 345 | 0.8992 | 0.7778 | 0.6947 | 0.9439 | 0.1531 | 0.1961 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
