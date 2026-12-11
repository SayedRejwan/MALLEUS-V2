# MALLEUS-V2 Evaluation Protocol

## Evidence rules

1. Every compared model uses the same patient-level split, seed set, threshold policy, calibration policy, and evaluation code.
2. Thresholds are selected on validation and frozen before test evaluation. Test labels never tune thresholds or calibration.
3. All confidence intervals resample studies, not individual views. Patients must not cross split boundaries.
4. Report at least three training seeds as mean ± standard deviation. Seed-level tests are paired by seed.
5. Per-study model comparisons use paired bootstrap intervals, DeLong for ROC-AUC, and McNemar for frozen decisions. Holm correction controls family-wise error across each comparison family.
6. Per-image or per-study observations are not substituted for independent training replicates in a t-test.
7. Small or single-class subgroups are flagged. Non-estimable AUC remains empty rather than becoming zero.
8. Missing demographic metadata is reported as unavailable. Sex is never inferred from names or radiographs.
9. Robustness is a controlled stress test: identical studies and predictor, deterministic corruptions, severity 1–5, with clean performance as the reference.
10. Subgroup disparity ratios are descriptive and are not EEOC or legal fairness claims.

## Prediction schema

Required columns:

| Column | Contract |
|---|---|
| `study_id` | Unique within model/seed/split; pairing key |
| `label` | Binary 0/1 ground truth |
| `probability` | Finite abnormal-class probability in [0,1] |
| `model` | Model or ablation identifier |
| `seed` | Training seed |
| `split` | train, validation, test, or external |

Optional observed metadata: `sex`, `anatomy`, `site`, `age_band`, `scanner`, or any explicit subgroup column. An external metadata CSV/Parquet may supply these by unique `study_id`.

## Study tensor schema for training/ablations

NPZ arrays support inline `images` N×V×C×H×W or a scalar relative path to a memory-mapped `.npy` image array. Images are normalized to [0,1]. Other arrays are `view_mask` N×V, `labels` N, `splits` N, `study_ids` N, and `patient_ids` N. Optional supervised arrays are `anatomy_labels` N, `anatomies` N, `boxes` N×V×4, and `box_mask` N×V. Boxes use normalized `[x_min, y_min, x_max, y_max]`. Splits are patient-safe and frozen; the loader rejects any patient appearing in multiple splits.

## Statistical interpretation

- DeLong tests correlated ROC-AUC estimates on the same studies.
- Paired bootstrap estimates the distribution of metric differences under study-level resampling.
- Exact McNemar tests discordant correctness at the frozen threshold.
- Seed comparison computes paired t-test plus Shapiro-Wilk diagnostics and Wilcoxon signed-rank. Wilcoxon is selected below five seed pairs or when the normality diagnostic fails.
- Effect size and uncertainty accompany p-values. Non-significance is not evidence of equivalence; an equivalence claim needs a prespecified margin and an equivalence test.
