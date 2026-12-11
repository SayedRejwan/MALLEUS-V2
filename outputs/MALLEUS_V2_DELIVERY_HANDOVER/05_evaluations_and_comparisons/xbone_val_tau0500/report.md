# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8953
- **pr_auc**: 0.8854
- **f1**: 0.7992
- **sensitivity**: 0.7286
- **specificity**: 0.9228
- **brier**: 0.1337
- **ece**: 0.1129
- **mce**: 0.2064

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8781 | 0.8067 | 0.7273 | 0.9457 | 0.1351 | 0.1267 | False |
| anatomy | FINGER | 175 | 0.8901 | 0.7821 | 0.7349 | 0.8696 | 0.1380 | 0.1219 | False |
| anatomy | FOREARM | 133 | 0.9063 | 0.8136 | 0.7500 | 0.9130 | 0.1331 | 0.1477 | False |
| anatomy | HAND | 167 | 0.8509 | 0.6275 | 0.4848 | 0.9604 | 0.1608 | 0.1138 | False |
| anatomy | HUMERUS | 135 | 0.9348 | 0.9037 | 0.9104 | 0.8971 | 0.1092 | 0.1602 | False |
| anatomy | SHOULDER | 194 | 0.8775 | 0.7955 | 0.7368 | 0.8889 | 0.1500 | 0.1012 | False |
| anatomy | WRIST | 237 | 0.9173 | 0.8229 | 0.7423 | 0.9571 | 0.1118 | 0.1267 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
