# MALLEUS-V2.1 — Master Delivery & Engineering Handover Package

**Package Path:** `f:\02_AI_ML_Projects\MALLEUS-V2\outputs\MALLEUS_V2_DELIVERY_HANDOVER`  
**Generated:** 2026-12-01 14:40 UTC  
**Version:** `malleus-v2` v2.1.0 (`git commit fa8a6f2e18ae2c7b941ae562fa9ebd23ad5ebff7`)  
**Owner & Sole Rights Holder:** Sayed Rejwan (Proprietary — Clean-Room Implementation; see `06_governance_and_research_docs/CONTRIBUTION_AGREEMENT.md`)

---

## 1. What Is Inside This Handover Folder

| Directory / File | Contents & Purpose |
|---|---|
| `00_START_HERE_HANDOVER.md` | **This guide:** architecture overview, setup, resume/eval CLI commands, current training state, and Sprint roadmap |
| `01_TRAINING_COMPARISON_VS_XBONE.md` | **Full Forensic Audit & Benchmark Report:** all X-BONE vs MALLEUS-V2 training runs, reconciled validation & held-out test tables, per-anatomy subgroup metrics, DeLong/McNemar p-values, temperature calibration (`ECE 0.1575 -> 0.0469`), corruption stress tests, and 6-point engineering root-cause analysis |
| `01_codebase/` | Complete clean-room `MALLEUS-V2` v2.1.0 Python package (`src/malleus/`, `tests/`, `configs/`, `examples/`, `docs/`, `pyproject.toml`) — **23/23 pytest passing, Ruff lint 100% clean** |
| `02_wheels_and_dist/` | Offline-installable built artifacts (`malleus_v2-2.1.0-py3-none-any.whl` and `malleus_v2-2.1.0.tar.gz`) |
| `03_data_contracts_and_splits/` | Frozen patient-disjoint MURA v1.1 contracts (`studies.npz`, `studies_manifest.csv`, `dataset_provenance.json`, `DATA_REGENERATION_GUIDE.md`) covering **14,656 studies / 14,052 patients / 0 split leakage** |
| `04_trained_checkpoints_and_logs/` | Trained `MALLEUS-V2` EMA checkpoints (`seed_43/best.pt` 20/20 ep; `seed_44/best.pt` 18/20 ep), training histories, `epoch_trajectories_all_runs.csv`, and provenance-clean X-BONE reference training logs for audit verification |
| `05_evaluations_and_comparisons/` | All real-data study predictions (`5,074` MALLEUS rows + `1,199` matched validation rows), 13 full HTML/Markdown/JSON/CSV evaluation bundles, ROC/PR/reliability/subgroup plots, paired DeLong/McNemar tables, multi-view GPU corruption robustness sweep, and side-by-side comparison figures |
| `06_governance_and_research_docs/` | Legal provenance ledger (`PROVENANCE.md`), contributor agreement, evaluation protocol, 283-paper SOTA landscape (`SOTA_LANDSCAPE_2026.md`), gap analysis, and locked `DEVELOPMENT_BLUEPRINT.md` |
| `MALLEUS_V2_Code_Docs_Results_Portable.zip` | Single-file lightweight archive of all code, wheels, manifests, logs, evaluations, figures, and docs (excluding large `.pt` weights for instant sharing/upload) |
| `MANIFEST_SHA256.json` | Cryptographic SHA-256 checksums and exact byte sizes of every file in this handover directory |

---

## 2. Current Training Status & Operational State

| Run | Status | Completed Epochs | Best Val ROC-AUC | Held-Out Test ROC-AUC | Calibrated Test ECE | Checkpoint Location |
|---|---|---:|---:|---:|---:|---|
| `seed_43` | **COMPLETE** | `20 / 20` (best ep 18) | **`0.8555`** | **`0.8642`** | **`0.0469`** ($T=0.433$) | `04_trained_checkpoints_and_logs/malleus_v2_runs/seed_43/best.pt` |
| `seed_44` | **PAUSED CLEANLY** | `18 / 20` (best ep 17) | **`0.8373`** | **`0.8546`** | **`0.0473`** ($T=0.438$) | `04_trained_checkpoints_and_logs/malleus_v2_runs/seed_44/best.pt` |
| `ens_43_44` | **EVALUATED** | 2-seed prob mean | **`0.8521`** | **`0.8670`** | — | Predictions in `05_evaluations_and_comparisons/` |
| `seed_45` | **PENDING** | `0 / 20` | — | — | — | Auto-launches via `malleus start` once `seed_44` finishes ep 19–20 |

> **Important Resume Note (`seed_44` & `seed_45`):** In the live workspace `f:\02_AI_ML_Projects\MALLEUS-V2\runs\malleus_full\seed_44\`, `last.pt` (430 MiB atomic epoch-18 state with model, EMA, AdamW, scheduler, GradScaler, and CUDA RNG states) was deliberately **left untouched without writing `validation_predictions.csv` into that folder**, so running `malleus start` will automatically resume `seed_44` at **Epoch 19/20**, finish Epochs 19–20, and immediately run `seed_45`!

---

## 3. Quickstart Commands (Windows PowerShell)

### A. Fresh Environment Setup (From Handover Codebase or Wheel)
```powershell
Set-Location "f:\02_AI_ML_Projects\MALLEUS-V2\outputs\MALLEUS_V2_DELIVERY_HANDOVER\01_codebase"
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.\.venv\Scripts\python.exe -m ruff check src tests examples
.\.venv\Scripts\python.exe -m pytest
```

### B. Resume Current Training (`seed_44` Epochs 19–20 + `seed_45` Epochs 1–20)
```powershell
Set-Location "f:\02_AI_ML_Projects\MALLEUS-V2"
.\.venv\Scripts\python.exe -m malleus.cli start
```

### C. Reproduce Calibrated Held-Out Test Evaluation & Statistical Comparison
```powershell
Set-Location "f:\02_AI_ML_Projects\MALLEUS-V2"
.\.venv\Scripts\python.exe -m malleus.cli evaluate `
  outputs\MALLEUS_V2_DELIVERY_HANDOVER\05_evaluations_and_comparisons\malleus_v2_predictions.csv `
  --output results\verify_s43_test_cal `
  --model malleus_full --seed 43 --split test `
  --threshold 0.5 --bootstrap 1000 --subgroups anatomy `
  --calibrate --validation-predictions outputs\MALLEUS_V2_DELIVERY_HANDOVER\05_evaluations_and_comparisons\malleus_v2_predictions.csv
```

---

## 4. Roadmap & Handover Next Steps

1. **Immediate (Finish Baseline V2.1 Matrix OR Apply Sprint 1.5 Recipe Parity First):**
   - Option A: Resume `malleus start` (~1h for `seed_44` ep 19–20 + ~9h for `seed_45`) to lock the 3-seed baseline row (`malleus_v2_1_unaugmented`).
   - Option B (Recommended in `01_TRAINING_COMPARISON_VS_XBONE.md` §6): Implement online GPU augmentations + ImageNet normalization + LLRD `(0.4/0.6/0.8/1.0, heads 4×)` + label smoothing `0.1` + OHEM + SWA in `training.py` to close the `-3.98` val AUC gap and cross the `0.8953–0.90+` Sprint 1 exit gate.
2. **Sprint 2 (Supervised Localization + Quantitative XAI Audit):**
   - Wire `F:\02_AI_ML\Bones Project\datasets\FracAtlas` (`717` fracture images / `922` bounding boxes + masks) into joint training (`localization_weight > 0`) + Score-CAM pointing-game / mask-IoU / energy / recall@k faithfulness table ($N \ge 50$ with Wilson 95% CIs).
3. **Sprint 3 (Baselines, Foundation Model Row & External Validation):**
   - Run `malleus ablate` and `malleus baselines` (`resnet18,resnet50,densenet121,vit_t`), MedGemma/SKELEX adapter comparison, and zero-shot external validation on `GRAZPEDWRI-DX`.
4. **Sprint 4–5 (Clinical Report Shell & Journal Submission):**
   - FastAPI DICOM/PNG study triage service + conformal prediction escalation wrapper + TRIPOD+AI / FUTURE-AI journal manuscript.

---

## 5. Non-Negotiable Governance & Clean-Room Rules
- **Proprietary Ownership:** All code, weights, configs, evaluations, and reports belong solely to **Sayed Rejwan**. Collaborators must sign `CONTRIBUTION_AGREEMENT.md` prior to any repository access or commit.
- **Clean-Room Isolation:** Never copy code, checkpoints, or figures from `F:\02_AI_ML\Bones Project\XBone*` into `MALLEUS-V2/src/`. X-BONE is cited strictly as published prior art.
- **Protocol Hygiene:** Never mix validation-selected thresholds or cross-protocol runs in one table; held-out `test` split (`n=1,338`) is inference-only with validation-frozen thresholds and validation-fitted temperature scaling.
