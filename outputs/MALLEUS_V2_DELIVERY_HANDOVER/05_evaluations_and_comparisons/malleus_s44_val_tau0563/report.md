# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8373
- **pr_auc**: 0.8364
- **f1**: 0.6176
- **sensitivity**: 0.4684
- **specificity**: 0.9607
- **brier**: 0.1781
- **ece**: 0.1328
- **mce**: 0.2124

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8406 | 0.6796 | 0.5303 | 0.9783 | 0.1725 | 0.1707 | False |
| anatomy | FINGER | 175 | 0.8337 | 0.5128 | 0.3614 | 0.9565 | 0.1886 | 0.1304 | False |
| anatomy | FOREARM | 133 | 0.8818 | 0.7000 | 0.5469 | 0.9855 | 0.1536 | 0.1450 | False |
| anatomy | HAND | 167 | 0.8024 | 0.3000 | 0.1818 | 0.9802 | 0.2050 | 0.1402 | False |
| anatomy | HUMERUS | 135 | 0.8692 | 0.7627 | 0.6716 | 0.9118 | 0.1615 | 0.1553 | False |
| anatomy | SHOULDER | 194 | 0.8029 | 0.5694 | 0.4316 | 0.9192 | 0.2013 | 0.1414 | False |
| anatomy | WRIST | 237 | 0.8777 | 0.7013 | 0.5567 | 0.9786 | 0.1594 | 0.1623 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
