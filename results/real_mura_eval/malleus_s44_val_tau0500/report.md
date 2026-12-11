# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8373
- **pr_auc**: 0.8364
- **f1**: 0.7063
- **sensitivity**: 0.5967
- **specificity**: 0.9244
- **brier**: 0.1781
- **ece**: 0.1328
- **mce**: 0.2124

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8406 | 0.7273 | 0.6061 | 0.9565 | 0.1725 | 0.1707 | False |
| anatomy | FINGER | 175 | 0.8337 | 0.6957 | 0.5783 | 0.9239 | 0.1886 | 0.1304 | False |
| anatomy | FOREARM | 133 | 0.8818 | 0.7500 | 0.6094 | 0.9855 | 0.1536 | 0.1450 | False |
| anatomy | HAND | 167 | 0.8024 | 0.3415 | 0.2121 | 0.9802 | 0.2050 | 0.1402 | False |
| anatomy | HUMERUS | 135 | 0.8692 | 0.8189 | 0.7761 | 0.8824 | 0.1615 | 0.1553 | False |
| anatomy | SHOULDER | 194 | 0.8029 | 0.7126 | 0.6526 | 0.8283 | 0.2013 | 0.1414 | False |
| anatomy | WRIST | 237 | 0.8777 | 0.7586 | 0.6804 | 0.9214 | 0.1594 | 0.1623 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
