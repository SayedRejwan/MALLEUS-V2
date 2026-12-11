# MALLEUS-V2

> Independent clean-room implementation owned by Sayed Rejwan. X-BONE (ICRPSET, IEEE, accepted 2026) is cited as prior art. No prior-collaboration assets are used.

MALLEUS-V2 is a multi-view musculoskeletal research framework with matched-protocol training, subgroup auditing, corruption stress tests, calibration, ablations, baseline comparison, and publication-ready statistical reports.

**License:** Proprietary. **Owner:** Sayed Rejwan.

## Implemented in V2.1

| Dimension | Output |
|---|---|
| Discrimination | ROC-AUC, PR-AUC, F1, sensitivity, specificity, precision, NPV, accuracy, balanced accuracy, MCC |
| Uncertainty | Study-level bootstrap 95% CIs for core metrics |
| Subgroups | Sex, anatomy, site, or custom observed metadata; intersectional audits; worst-group and disparity summaries |
| Calibration | Brier, log loss, uniform/quantile ECE, MCE, calibration intercept/slope, reliability plot, validation-only temperature scaling |
| Robustness | Gaussian noise, shot noise, blur, contrast, brightness, JPEG; severity sweeps; direct multi-view checkpoint evaluation |
| Ablations | CVA-2, pooling, MLP fusion, localization head, typing head, PCGrad, EMA through one training path |
| Baselines | ResNet18/50, DenseNet121, ViT-T, Swin-T/B under shared splits and threshold policy |
| Statistical comparison | Paired bootstrap, DeLong ROC-AUC test, exact McNemar, paired t-test diagnostics, Wilcoxon, Cohen's dz, Holm correction |
| Reports | CSV, JSON, Markdown, HTML, ROC/PR/reliability/subgroup/robustness figures |
| Protocol integrity | Config hashes, Git commit recording, patient-leakage rejection, explicit missing/non-estimable results |

The full protocol is in `docs/EVALUATION_PROTOCOL.md`. The locked model/training specification remains in `docs/research/DEVELOPMENT_BLUEPRINT.md`.

## Install on Windows

Run from the repository root in PowerShell:

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m malleus.cli --help
```

The CLI is also installed as `.venv\Scripts\malleus.exe`. The examples below use `python -m malleus.cli` so the interpreter is explicit.

## One-command MURA training

The `start` command checks the raw MURA installation, prepares `data\studies.npz` if missing, creates frozen patient-safe splits, writes memory-mapped 320 px study tensors, and runs seeds 43/44/45 on CUDA with AMP:

```powershell
Set-Location "F:\02_AI_ML_Projects\MALLEUS-V2"; .\.venv\Scripts\python.exe -m malleus.cli start
```

The default raw dataset location is `G:\Downloads\archive\MURA-v1.1`. Override it with `--mura-root "D:\path\MURA-v1.1"` if moved. Use `--seed 43` for one run. Completed seed directories are skipped by default. Unfinished seeds reload `last.pt` automatically. `--no-skip-completed` truly restarts completed seed runs in place for the same seed.

Each epoch atomically updates `last.pt`, including model, EMA, optimizer, scheduler, AMP scaler, RNG state, completed epoch, history, best score, early-stopping state, configuration hash, and a dataset fingerprint. Rerunning the same command resumes from the last completed epoch. It rejects a different protocol or changed study contract; use a new `--output` for that run.

Preprocessing and training both have live progress bars. Training displays epoch/batch progress, running loss, validation AUC, best score, early-stopping patience, and peak GPU memory in `history.json`. Interrupted training resumes automatically; model selection still uses `best.pt`. The first run also obtains the configured pretrained Swin-T weights. Test data is not used for model selection or validation predictions.

To run only preprocessing:

```powershell
.\.venv\Scripts\python.exe -m malleus.cli prepare-mura
```

The prepared image array is float16 and memory-mapped from `data\studies_images\images.npy`; `data\studies.npz` stores labels and metadata. This avoids loading the full image collection into RAM. `data\studies_manifest.csv` and `dataset_provenance.json` record split and truncation details.

## Evaluate real study predictions

Required prediction columns: `study_id,label,probability,model,seed,split`. Optional columns such as `sex,anatomy,site,age_band,scanner` can be embedded or joined from a separate metadata CSV/Parquet containing unique `study_id` records.

```powershell
.venv\Scripts\python.exe -m malleus.cli evaluate data\predictions.csv `
  --output results\malleus_seed43 `
  --model malleus_full --seed 43 --split test `
  --metadata data\study_metadata.csv `
  --threshold 0.563 --bootstrap 2000 `
  --subgroups sex,anatomy,site `
  --intersections sex,anatomy
```

This creates `overall.csv/json`, `subgroups.csv`, `disparities.json`, `protocol.json`, ROC/PR/reliability/subgroup figures, and `report.md/html`.

**MURA does not supply dependable sex labels in its standard prediction manifests.** Supply observed metadata separately. MALLEUS never infers sex from names or images. Missing subgroups and one-class AUCs remain explicitly unavailable.

### Validation-fitted calibration

```powershell
.venv\Scripts\python.exe -m malleus.cli evaluate data\predictions.csv `
  --output results\malleus_seed43_calibrated `
  --model malleus_full --seed 43 --split test `
  --calibrate --validation-predictions data\predictions.csv `
  --threshold 0.563 --bootstrap 2000
```

The command selects only the same model/seed's `validation` rows for fitting. It refuses calibration without validation predictions. The fitted temperature is serialized in `calibration.json` before test probabilities are transformed.

## Compare models statistically

Study-level paired comparison for one seed:

```powershell
.venv\Scripts\python.exe -m malleus.cli compare data\all_model_predictions.csv `
  --output results\paired_comparison `
  --reference malleus_full --seed 43 --split test --bootstrap 5000
```

Multi-seed paired comparison:

```powershell
.venv\Scripts\python.exe -m malleus.cli compare-seeds data\all_model_predictions.csv `
  --output results\seed_comparison `
  --reference malleus_full --split test --metric roc_auc
```

The first command requires identical study sets and labels for both models. The second matches results by seed and reports both paired t-test and Wilcoxon diagnostics. Fewer than five seed pairs default to Wilcoxon because normality cannot be diagnosed reliably. P-values are Holm-adjusted within comparison families and accompanied by effect sizes and CIs. Non-significance is not treated as equivalence.

## Noise and corruption robustness

### Direct multi-view MALLEUS checkpoint

The NPZ contract is `images` N×V×C×H×W normalized to [0,1], `view_mask` N×V, `labels`, `splits`, `study_ids`, and `patient_ids`. Optional supervised arrays are `anatomy_labels`, `boxes`, and `box_mask`. The loader rejects patients appearing in multiple splits.

```powershell
.venv\Scripts\python.exe -m malleus.cli robustness-model data\studies.npz checkpoints\malleus\best.pt `
  --output results\robustness --split test `
  --corruptions gaussian_noise,shot_noise,blur,contrast,brightness,jpeg `
  --severities 1,2,3,4,5 --threshold 0.563 --batch-size 4
```

Every valid view is corrupted deterministically, padded views stay excluded, and study predictions pass through the saved model. Outputs include clean-to-corrupted ROC-AUC/F1 drops, Brier/ECE increases, worst-condition performance, and severity plots.

### Generic image predictor

For another model, provide `study_id,image_path,label` in a manifest and a Python callable formatted as `package.module:function`. The callable receives an N×H×W[×C] float32 batch in [0,1] and returns one abnormal-class probability per image.

```powershell
.venv\Scripts\python.exe -m malleus.cli robustness data\image_manifest.csv `
  --predictor my_model.inference:predict_batch `
  --output results\baseline_robustness
```

## Train matched ablations and baselines

The default configuration is `configs/malleus_full.yaml`. The MURA recipe uses pretrained Swin-T weights; baselines inherit this setting so matched runs use equivalent initialization when the backbone supports it. Check weight licenses before redistribution.

```powershell
.venv\Scripts\python.exe -m malleus.cli train data\studies.npz configs\malleus_full.yaml `
  --output runs\malleus_full\seed_43 --seed 43

.venv\Scripts\python.exe -m malleus.cli ablate data\studies.npz configs\malleus_full.yaml `
  --output results\ablations `
  --variants malleus_full,no_cva2,max_pool,mlp_fusion,no_localization,no_typing,classification_only,no_pcgrad,no_ema

.venv\Scripts\python.exe -m malleus.cli baselines data\studies.npz configs\malleus_full.yaml `
  --output results\baselines `
  --backbones resnet18,resnet50,densenet121,vit_t
```

Both experiment commands include the full reference model, use every configured seed, and emit raw predictions plus per-seed metrics, mean±SD summaries, paired comparisons, seed comparisons, and an HTML report. They share `train_model()` and `predict_studies()`; an ablation cannot silently fall back to a different optimizer or evaluation path.

## Synthetic verification demo

The demo generates explicitly synthetic fixtures, not patient data or clinical evidence:

```powershell
.venv\Scripts\python.exe examples\synthetic_demo.py results\synthetic_input
.venv\Scripts\python.exe -m malleus.cli evaluate results\synthetic_input\synthetic_predictions.csv --output results\synthetic_eval --model malleus_full --seed 43 --split test --bootstrap 100 --intersections sex,anatomy --min-group-size 10 --calibrate --validation-predictions results\synthetic_input\synthetic_predictions.csv
.venv\Scripts\python.exe -m malleus.cli compare results\synthetic_input\synthetic_predictions.csv --output results\synthetic_compare --reference malleus_full --seed 43 --split test --bootstrap 100
.venv\Scripts\python.exe -m malleus.cli compare-seeds results\synthetic_input\synthetic_predictions.csv --output results\synthetic_seed_compare --reference malleus_full --split test
.venv\Scripts\python.exe -m malleus.cli robustness results\synthetic_input\image_manifest.csv --predictor examples.synthetic_demo:mean_predictor --output results\synthetic_robustness --severities 1,3,5
```

Synthetic numbers verify execution only. They must never enter a paper results table.

## Repository map

```text
src/malleus/
  config.py             versioned protocol and named ablations
  predictions.py        strict prediction and metadata contracts
  metrics.py            discrimination, clinical metrics, calibration, CIs
  subgroups.py          subgroup/intersection audits and disparities
  statistics.py         DeLong, paired bootstrap, McNemar, seed tests, Holm
  calibration.py        validation-only temperature scaling
  robustness.py         image corruptions and generic stress tests
  robustness_model.py   direct multi-view checkpoint stress tests
  models.py             multi-view model and backbone/fusion variants
  training.py           shared training/inference/ablation engine
  analysis.py           multi-seed summaries and comparison orchestration
  evaluation.py         reconciled evaluation path
  reporting.py          JSON/CSV/Markdown/HTML/figures
  cli.py                installed command surface
tests/                  known-answer, edge-case, model, training, integration tests
configs/                locked experiment configurations
examples/               synthetic verification fixtures
docs/                   roadmap, provenance, protocol, decisions
```

## Verification and research boundary

```powershell
.venv\Scripts\python.exe -m ruff check src tests examples
.venv\Scripts\python.exe -m pytest
```

The implementation and synthetic execution are verified locally. MURA/FracAtlas performance, demographic results, external validation, and claims of superiority remain unmeasured until the corresponding real-data, multi-seed runs complete. See `docs/decisions/2026-11-30-evaluation-framework.md` for scope and interpretation limits.

## Team rules

Read and sign `CONTRIBUTION_AGREEMENT.md` before the first collaborator commit. No forks, mirrors, weight redistribution, or authorship changes without written owner approval.
