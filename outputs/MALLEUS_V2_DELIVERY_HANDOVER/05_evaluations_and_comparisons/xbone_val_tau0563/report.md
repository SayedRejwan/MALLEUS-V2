# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8953
- **pr_auc**: 0.8854
- **f1**: 0.7878
- **sensitivity**: 0.6933
- **specificity**: 0.9455
- **brier**: 0.1337
- **ece**: 0.1129
- **mce**: 0.2064

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8781 | 0.7931 | 0.6970 | 0.9565 | 0.1351 | 0.1267 | False |
| anatomy | FINGER | 175 | 0.8901 | 0.7755 | 0.6867 | 0.9239 | 0.1380 | 0.1219 | False |
| anatomy | FOREARM | 133 | 0.9063 | 0.8288 | 0.7188 | 0.9855 | 0.1331 | 0.1477 | False |
| anatomy | HAND | 167 | 0.8509 | 0.6061 | 0.4545 | 0.9703 | 0.1608 | 0.1138 | False |
| anatomy | HUMERUS | 135 | 0.9348 | 0.9023 | 0.8955 | 0.9118 | 0.1092 | 0.1602 | False |
| anatomy | SHOULDER | 194 | 0.8775 | 0.7692 | 0.6842 | 0.9091 | 0.1500 | 0.1012 | False |
| anatomy | WRIST | 237 | 0.9173 | 0.8023 | 0.7113 | 0.9571 | 0.1118 | 0.1267 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
