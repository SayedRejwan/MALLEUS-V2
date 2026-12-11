# MALLEUS-V2 evaluation report

## Overall

- **n**: 120.0000
- **roc_auc**: 0.9208
- **pr_auc**: 0.9127
- **f1**: 0.8430
- **sensitivity**: 0.8500
- **specificity**: 0.8333
- **brier**: 0.1132
- **ece**: 0.0607
- **mce**: 0.2006

## Subgroup performance

| group_column | group | n | roc_auc | f1 | sensitivity | specificity | brier | ece | small_sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sex | female | 60 | 0.9189 | 0.8438 | 0.9000 | 0.7667 | 0.1174 | 0.0875 | False |
| sex | male | 60 | 0.9300 | 0.8421 | 0.8000 | 0.9000 | 0.1091 | 0.0898 | False |
| anatomy | ELBOW | 32 | 0.9727 | 0.9091 | 0.9375 | 0.8750 | 0.0728 | 0.0910 | False |
| anatomy | HAND | 28 | 0.6888 | 0.6667 | 0.7143 | 0.5714 | 0.2525 | 0.2865 | False |
| anatomy | SHOULDER | 28 | 0.9898 | 0.9630 | 0.9286 | 1.0000 | 0.0408 | 0.1069 | False |
| anatomy | WRIST | 32 | 0.9531 | 0.8387 | 0.8125 | 0.8750 | 0.0952 | 0.1243 | False |
| sex × anatomy | female × ELBOW | 16 | 1.0000 | 0.9412 | 1.0000 | 0.8750 | 0.0604 | 0.0932 | False |
| sex × anatomy | female × HAND | 14 | 0.5510 | 0.5882 | 0.7143 | 0.2857 | 0.3322 | 0.4092 | False |
| sex × anatomy | female × SHOULDER | 14 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0165 | 0.0773 | False |
| sex × anatomy | female × WRIST | 16 | 0.9688 | 0.8750 | 0.8750 | 0.8750 | 0.0747 | 0.0422 | False |
| sex × anatomy | male × ELBOW | 16 | 0.9531 | 0.8750 | 0.8750 | 0.8750 | 0.0851 | 0.0889 | False |
| sex × anatomy | male × HAND | 14 | 0.8776 | 0.7692 | 0.7143 | 0.8571 | 0.1728 | 0.2184 | False |
| sex × anatomy | male × SHOULDER | 14 | 0.9592 | 0.9231 | 0.8571 | 1.0000 | 0.0651 | 0.1836 | False |
| sex × anatomy | male × WRIST | 16 | 0.9219 | 0.8000 | 0.7500 | 0.8750 | 0.1158 | 0.2065 | False |

## Noise and corruption robustness

_No rows available._

## Paired statistical comparisons

_No rows available._

## Protocol notes

- Thresholds and calibration are validation-derived and frozen before test evaluation.
- Confidence intervals use study-level resampling.
- Seed-level tests are reported with effect sizes; few seeds limit statistical power.
- Subgroup disparities are descriptive, not an EEOC or legal fairness determination.
