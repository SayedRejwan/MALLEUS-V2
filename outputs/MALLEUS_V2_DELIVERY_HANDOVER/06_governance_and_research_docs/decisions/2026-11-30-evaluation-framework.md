# Decision: MALLEUS-V2.1 evaluation and robustness framework

Date: 2026-11-30
Owner direction: add subgroup performance, noisy-input robustness, component ablations, calibration, discrimination, and statistical model comparison; improve beyond X-BONE and complete the implementation.

## Locked implementation decisions

1. **One prediction contract:** every evaluation consumes `study_id,label,probability,model,seed,split`. Duplicate run/study rows are rejected.
2. **Observed demographics only:** sex and other attributes come from metadata. No inference from names or radiographs. Missing metadata is reported, never imputed as a demographic identity.
3. **Study-level uncertainty:** bootstrap resampling occurs at study level. Paired model comparisons require identical study sets and ground truth.
4. **Frozen test policy:** thresholds are externally supplied and recorded. Temperature scaling fits validation only and is serialized before test transformation.
5. **Calibration completeness:** Brier/log loss/ECE/MCE accompany ROC-AUC/PR-AUC/F1 and clinical confusion-matrix metrics. Calibration slopes under complete separation are non-estimable, not extreme numeric claims.
6. **Subgroup transparency:** report sample counts, prevalence, CIs, small-sample flags, intersectional groups, worst-group results, and higher/lower-is-better direction. Disparity ratios remain descriptive and non-EEOC.
7. **Direct robustness:** six deterministic corruption families at severity 1–5. Multi-view checkpoints use N×V×C×H×W tensors with unchanged masks and study inference.
8. **Matched ablations:** every variant changes only its named model/training field and passes through `train_model()` with all other settings unchanged. Full, pooling, head, PCGrad, and EMA variants share the same inference path.
9. **Statistical discipline:** DeLong for correlated AUC, exact McNemar for frozen decisions, paired bootstrap for metric deltas, paired seed tests with normality diagnostics and Wilcoxon fallback, Holm correction, and Cohen's dz. Study-level observations are not treated as independent training seeds.
10. **Artifact provenance:** configuration hashes and Git commits are recorded. Non-estimable values remain null/empty rather than zero.

## Verification boundary

The package, command surface, and report generation are exercised with known-answer tests, synthetic fixtures, and a real one-epoch ResNet training/checkpoint/inference/noise smoke run. These are software verification results only.

Not yet established: real MURA parity, FracAtlas localization performance, sex-subgroup results on clinical data, external validation, foundation-model comparisons, or superiority over X-BONE. Those require the full locked GPU experiment matrix and real metadata. No such values are fabricated in this repository.

## Next execution gate

Prepare patient-frozen NPZ study tensors and observed metadata, select validation thresholds, then run seeds 43/44/45 for the full model and matched variants. Use `compare`, `compare-seeds`, and `robustness-model` outputs for the paper tables. Test data must not influence checkpoint, threshold, or calibration selection.
