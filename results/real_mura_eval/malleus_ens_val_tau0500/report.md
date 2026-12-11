# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8521
- **pr_auc**: 0.8522
- **f1**: 0.7148
- **sensitivity**: 0.5985
- **specificity**: 0.9380
- **brier**: 0.1738
- **ece**: 0.1372
- **mce**: 0.2600

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8427 | 0.7568 | 0.6364 | 0.9674 | 0.1639 | 0.1643 | False |
| anatomy | FINGER | 175 | 0.8643 | 0.6462 | 0.5060 | 0.9457 | 0.1844 | 0.1747 | False |
| anatomy | FOREARM | 133 | 0.8972 | 0.7890 | 0.6719 | 0.9710 | 0.1471 | 0.1379 | False |
| anatomy | HAND | 167 | 0.8105 | 0.4368 | 0.2879 | 0.9802 | 0.2028 | 0.1542 | False |
| anatomy | HUMERUS | 135 | 0.8933 | 0.8189 | 0.7761 | 0.8824 | 0.1580 | 0.1649 | False |
| anatomy | SHOULDER | 194 | 0.8113 | 0.6946 | 0.6105 | 0.8586 | 0.2038 | 0.1470 | False |
| anatomy | WRIST | 237 | 0.8914 | 0.7765 | 0.6804 | 0.9500 | 0.1513 | 0.1652 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
