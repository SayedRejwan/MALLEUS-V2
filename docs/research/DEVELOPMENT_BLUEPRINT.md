# MALLEUS V2 — Development Blueprint (evidence-locked engineering spec)

Date: 2026-11-14 | Feeds: `docs/V2_UPGRADE_ROADMAP.md` (sprint order) | Evidence: `SOTA_LANDSCAPE_2026.md`,
`GAP_ANALYSIS_AND_V2_TARGETS.md` | Recipe source (provenance-clean): XBone/src/config.py (own work).

Clean-room law: this document is the SPEC. Code is written from it, never copied from XBone.
Every divergence from spec requires a dated line in `docs/decisions/`.

---

## 0. Repository skeleton (Sprint 1 creates this)

```
src/malleus/
  config.py            # single source of truth (spec table below); no hyperparameter lives elsewhere
  data/
    mura.py            # study-tree loader, patient-level, view padding + view-mask
    fracatlas.py       # bbox + mask loader (922 instances / 717 images)
    grazpedwri.py      # (Sprint 3) external eval loader, wrist subset
    splits.py          # patient-level splitting, frozen test carve, seed registry
    transforms.py      # train/eval augs at 320px and 512px schedules
  models/
    backbone.py        # hierarchical Swin-T (torchvision swin_t) + Swin-B option (Sprint 3)
    fusion.py          # CVA-2: attention pooling across views + spatial-preserving attention map
    heads.py           # cls head, loc head (bbox reg + IoU aux), type head (7 anatomy classes)
    malleus.py         # assembly + forward contract: views[] -> study dict
    baselines.py       # ResNet18/50, DenseNet121, ViT-T wrappers (Sprint 3)
  engine/
    loss.py            # focal (a=0.50, g=2.0) + label smoothing 0.1; GIoU + IoU aux (loc); KL (type)
    pcgrad.py          # gradient surgery across task losses
    ohem.py            # 3-stage schedule
    schedule.py        # warmup-cosine + LLRD
    ema_swa.py         # EMA 0.999 + SWA from epoch 15
    train.py           # AMP loop, grad-accum 16, early stop, throttling off on cloud
  eval/
    metrics.py         # AUC, PR-AUC, F1, sens/spec, per-anatomy tables, ADR, ECE, Brier
    cam.py             # Score-CAM (gradient-free, arXiv:1910.01279)
    cam_audit.py       # pointing game, mask-IoU, energy fraction, recall@k + Wilson CI
    run_eval.py        # single reconciled code path for every table in the paper
  product/             # (Sprint 4) FastAPI, DICOM ingest, report renderer
scripts/
  train.py eval.py ablate.py cam_eval.py cross_eval.py   # entrypoints, one flag set per protocol
tests/
  data_integrity.py    # loader unit tests, split-leakage test (no patient overlap), config tests
docs/decisions/       # dated engineering decisions (author-order record lives here too)
```

## 1. Spec table (headline recipe, feature-parity target — Sprint 1 exit reference)

From XBone/src/config.py (own work; provenance ledger row exists):

| Parameter | Value | Rationale (carried from X-BONE engineering) |
|---|---|---|
| Backbone | swin_t (hierarchical), 320px | validated best.pth run |
| Fusion | attention (CVA); V2 evolves to attention pooling + spatial map | the core contribution |
| Views/study | up to 4, padding + view-mask | MURA studies 1–13 views, truncation to 4 |
| Batch | 1 × grad-accum 16 | variable view counts preclude batching; effective 16 |
| Epochs / seed | 20 / 43 (seeds 43/44/45 in V2) | SWA fires at e15 = int(20*0.75) |
| Optimizer | AdamW lr 5e-5, wd 1e-5 | 1e-4 wd over-regularized; fought focal dynamics |
| LLRD mults | backbone stages 0→3: 0.4/0.6/0.8/1.0; proj 6.0; fusion 2.0; heads 4.0 | cold-start heads need high mults |
| Warmup | 5 epochs linear from 1e-6 | protects pretrained weights from head spikes |
| Loss | focal α=0.50 γ=2.0, label smoothing 0.1 | MURA positive prevalence ~38.5% |
| MTL weights | ALPHA 1.0 (cls), BETA (loc: 0.0 on MURA-only, >0 when FracAtlas joint), GAMMA 0.5 (type) | loc supervision only exists on FracAtlas |
| OHEM | warmup 5 epochs; stage2 to e10 @ ratio 0.80; stage3 @ 0.60 | hard-example focus post-warmup |
| EMA / SWA | 0.999 / from e15 | stability + late-phase averaging |
| PCGrad | on | +1.2 AUC pts vs naive MTL (X-BONE result, re-verify in V2) |
| Early stop | patience 7, min_delta 0.001 (val AUC) | |
| τ (threshold) | 0.563 global + per-anatomy (ELBOW .50, FINGER .55, FOREARM .35, HAND .45, HUMERUS .35, SHOULDER .50, WRIST .85) | Youden from val; WRIST high to suppress arthritis FPs |
| AMP | on (auto-off CPU) | |

KNOWN V1 DRIFT to fix in V2: X-BONE paper text says 15 epochs / EMA 0.9995 / wd 0.01 while the shipped
config ran 20 / 0.999 / 1e-5. V2 rule: **the config file is the only truth; the paper cites the config
hash.** The published V2 tables will print the commit hash + config dump in an appendix.

## 2. Sprint 1 — clean-room core (exit gate: AUC within ±0.01 of 0.8953-class on MURA valid)

Data layer:
- MURA loader: study tree from train_image_paths.csv / valid_*, patient ID parsed from path
  (patient-level identity is the split key), 320px, per-view tensor + view-mask, anatomy label from path.
- Splits: official train/valid kept; carve held-out TEST from train (patient-level, stratified by
  anatomy, seed-registered, frozen file committed: `data/splits/test_patients.json`). Validation stays
  for model selection + τ; test touched exactly once per final model. Add a leakage unit test:
  assert empty intersection of patient sets across splits.
- FracAtlas loader: image → bbox list (COCO-format annotations), 7-region labels, masks for the XAI
  audit. Joint-training protocol flag: `--loc-supervision {mura_only, joint}`.

Model layer:
- fusion.py (CVA-2): per-view features from Swin stages → attention pooling across views (learned query
  per study) + spatial-preserving attention map exposed for the XAI audit and for the loc head. Contract:
  returns (study_token, spatial_map, per_view_tokens).
- heads.py: cls (binary), loc (per-view anchor-free bbox regression + IoU auxiliary — anchor-free to
  avoid anchor tuning; GIoU loss), type (7 anatomy classes from path-encoded labels, KL target).
- Loss: L = ALPHA*L_cls + BETA*L_loc + GAMMA*L_type; PCGrad applied across the three task gradients
  before optimizer step.

Engine: spec table above, 1:1. Verify OHEM/EMA/SWA/LLRD/PCGrad all active (v1's run_ablation.py bug:
plain AdamW+cosine with none of the headline machinery — the cross-protocol root cause; V2's ablation
entrypoint shares train.py's code path with a variant flag, so this cannot recur).

Eval harness: single `run_eval.py` produces every table: overall + per-anatomy (AUC, PR-AUC, F1, sens,
spec at frozen τ), ADR (with non-EEOC disclaimer line), ECE + Brier, ROC/CM artifacts. Same code path
for every model — no per-notebook metrics.

Exit gate: seed 43 MURA-valid AUC in [0.8853, 0.9053]; then seeds 44/45 (mean±sd). Then held-out test
row recorded once. Wall-clock reference: parity Stage-1 fidelity run ≈ 1 h on the local GPU (from the
X-BONE camera-ready session, 2026-11-14) → Sprint 1 core ≈ 3–4 GPU-hours + debug cycles.

## 3. Sprint 2 — supervised localization + XAI audit (exit: loc mAP + faithfulness table)

Localization:
- FracAtlas joint training: BETA > 0 schedule (start 0.25, sweep {0.1, 0.25, 0.5}); mAP50 on FracAtlas
  val split; YOLOv8n matched-protocol reference row (same split, same 320px input) for honest context —
  the aux head does not have to beat a pure detector, it has to be useful jointly.
- Report loc results per anatomy + mAP50/mAP50-95.

XAI audit (the first-in-subfield table):
- Score-CAM per view, aggregated via the spatial-preserving fusion map.
- Metrics on FracAtlas GT boxes/masks, N ≥ 50 abnormal studies: pointing game accuracy, mask-IoU,
  energy fraction (energy inside GT mask vs total), recall@k (k = 10% pixels), chance-level baselines
  (uniform / center prior) for reference. Wilson 95% CI everywhere. Per-anatomy breakdown.
- Metric implementations follow the prior project's cam_evaluation.py interface (pointing game / IoU /
  energy / recall@k — own code, clean). Pointing-game origin citation: Zhang et al. ECCV 2018
  [CITATION NEEDED — verify exact reference before submission].

## 4. Sprint 3 — performance ceiling + baselines + FM row + external validation

- 512px mixed-resolution schedule (320 → 512 fine-tune phase, augment schedule preserved), Swin-B option.
- TTA: rot/flip ensemble per view + multi-seed weight averaging (3 seeds).
- Baseline sweep under IDENTICAL protocol (same splits, same τ policy, same training code path):
  ResNet18, ResNet50, DenseNet121, ViT-T — multi-view with the same CVA-2 fusion (architecture hold-out)
  AND single-view pooled variants (multi-view value isolation). This yields the two tables reviewers
  demanded (baseline DL + multi-view ablation) with no protocol mixing.
- Fusion ablation (parity rerun, same code path): CVA-2 vs max-pool vs MLP, seeds 43/44/45 — the
  v1 provenance bug structurally fixed.
- Head ablation: full MTL vs cls-only vs cls+loc vs cls+type (reviewer R1 item).
- FM comparison row: MedGemma-class vision encoder (arXiv:2511.05600 protocol) + adapter, identical
  splits/τ policy. Optional SKELEX-class init if usable weights + license allow (arXiv:2602.03076).
- External validation: GRAZPEDWRI-DX wrist subset, zero-shot (no domain training): study-level AUC on
  abnormal/normal tags + loc mAP vs their objects. No fine-tuning on GRAZPEDWRI-DX before the final
  frozen model — otherwise it is not external validation.
- Headline table: MALLEUS vs baselines vs X-BONE-baseline, all matched protocol, 3 seeds.

## 5. Sprint 4 — clinical product shell (exit: end-to-end demo artifact)

- FastAPI: `/studies` (DICOM/PNG ingest, multi-view), `/predict` (verdicts + per-anatomy breakdown +
  heatmap overlays PNG), `/report` (JSON + HTML + PDF).
- Report renderer: per-anatomy verdict, confidence, per-view heatmap crops, per-anatomy thresholds,
  ADR/fairness footnote (non-EEOC disclaimer), model card link.
- Safety layer (FRAC-MAS precedent, arXiv:2608.28662): conformal prediction sets at fixed error level
  (α = 0.1) per anatomy; escalation flag when the conformal set contains both classes or the study
  has >3 uncertain views. Report shows "auto-confirm vs escalate" disposition.
- DICOM: pydicom ingest with de-identification pass-through check (no PHI in report).
- Packaging: Docker (CUDA base), model card aligned to FUTURE-AI + TRIPOD+AI checklists.

## 6. Sprint 5 — V2 paper

- Venue class (decide at Sprint 3 exit): medical-imaging engineering journals (e.g., Computerized
  Medical Imaging and Graphics, IEEE J-BHI class, BMC Medical Imaging) or strong applied conferences.
  Evidence-complete submission: C1–C6 all green + reporting standards checklist (TRIPOD+AI for model
  reporting; CONSORT-AI/DECIDE-AI only if any prospective claim is made — otherwise out of scope).
- Authorship per `CONTRIBUTION_AGREEMENT.md` + docs/decisions/ record.
- The claims table (GAP_ANALYSIS §3) maps 1:1 to the results section; any claim without a gate row
  gets cut, not defended.

## 7. Experiment matrix & GPU budget (local GPU, ~1 h per full MURA run reference)

| Block | Runs | Est. wall |
|---|---|---|
| Sprint 1 fidelity + seeds | 3 | ~3 h |
| Sprint 1 debug/repro cycles | — | ~3–5 h |
| Fusion ablation (3 variants × 3 seeds) | 9 | ~9 h |
| Head ablation (4 variants × 3 seeds) | 12 | ~12 h |
| Baselines (4 models × 3 seeds × {multi-view, single-view}) | 24 | ~24 h |
| 512px / Swin-B / TTA phase | 6 | ~12 h |
| FracAtlas joint + BETA sweep | 6 | ~4 h |
| YOLOv8 reference | 2 | ~1 h |
| FM adapter row | 3 | ~2 h |
| Cross-dataset evals (inference only) | — | ~2 h |
| **Total** | **~68 runs** | **~70–75 GPU-hours** |

Feasible on the local GPU in 2–3 weeks of nights; Kaggle as overflow. Log every run with config hash +
git commit (v1 lesson: protocol provenance must be mechanical, not narrative).

## 8. Risks & counter-measures

| Risk | Counter-measure |
|---|---|
| View padding at 4 truncates long studies (1–13 views) | view-mask already in spec; Sprint 1 logs truncation rate; if >5% studies truncated, raise to 6 and re-gate |
| FracAtlas small (922 instances) overfits loc head | BETA sweep starts low; loc head shares backbone (multi-task regularizes); report per-anatomy mAP |
| GRAZPEDWRI-DX label schema differs (lines/polygons, pediatric) | external eval only, mapping documented in loader; no training; report as cross-domain stress test |
| FM row shows MedGemma beating us on AUC | that is a legitimate finding — position contribution on multi-view + audited XAI + product, not raw AUC alone |
| Reviewer protocol suspicion (v1 scar) | every table row carries split + seeds + threshold policy + config hash |
| Conformal calibration drifts across anatomies | calibrate per-anatomy conformal sets on val, frozen before test |
