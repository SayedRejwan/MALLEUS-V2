# MALLEUS-V2 evaluation report

## Overall

- **n**: 1199.0000
- **roc_auc**: 0.8555
- **pr_auc**: 0.8541
- **f1**: 0.7005
- **sensitivity**: 0.5781
- **specificity**: 0.9410
- **brier**: 0.1714
- **ece**: 0.1293
- **mce**: 0.2322

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| anatomy | ELBOW | 158 | 0.8412 | 0.7568 | 0.6364 | 0.9674 | 0.1581 | 0.1386 | False |
| anatomy | FINGER | 175 | 0.8785 | 0.6508 | 0.4940 | 0.9783 | 0.1822 | 0.2013 | False |
| anatomy | FOREARM | 133 | 0.8913 | 0.7706 | 0.6562 | 0.9565 | 0.1445 | 0.1292 | False |
| anatomy | HAND | 167 | 0.7997 | 0.4835 | 0.3333 | 0.9703 | 0.2013 | 0.1582 | False |
| anatomy | HUMERUS | 135 | 0.9023 | 0.8160 | 0.7612 | 0.8971 | 0.1568 | 0.1636 | False |
| anatomy | SHOULDER | 194 | 0.8096 | 0.6375 | 0.5368 | 0.8586 | 0.2077 | 0.1193 | False |
| anatomy | WRIST | 237 | 0.8962 | 0.7470 | 0.6392 | 0.9500 | 0.1450 | 0.1393 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
