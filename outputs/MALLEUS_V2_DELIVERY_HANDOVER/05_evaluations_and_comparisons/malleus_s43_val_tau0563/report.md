# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8555
- **pr_auc**: 0.8541
- **f1**: 0.6100
- **sensitivity**: 0.4535
- **specificity**: 0.9728
- **brier**: 0.1714
- **ece**: 0.1293
- **mce**: 0.2322

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8412 | 0.7103 | 0.5758 | 0.9674 | 0.1581 | 0.1386 | False |
| anatomy | FINGER | 175 | 0.8785 | 0.4771 | 0.3133 | 1.0000 | 0.1822 | 0.2013 | False |
| anatomy | FOREARM | 133 | 0.8913 | 0.7308 | 0.5938 | 0.9710 | 0.1445 | 0.1292 | False |
| anatomy | HAND | 167 | 0.7997 | 0.3000 | 0.1818 | 0.9802 | 0.2013 | 0.1582 | False |
| anatomy | HUMERUS | 135 | 0.9023 | 0.7692 | 0.6716 | 0.9265 | 0.1568 | 0.1636 | False |
| anatomy | SHOULDER | 194 | 0.8096 | 0.4885 | 0.3368 | 0.9596 | 0.2077 | 0.1193 | False |
| anatomy | WRIST | 237 | 0.8962 | 0.6974 | 0.5464 | 0.9857 | 0.1450 | 0.1393 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
