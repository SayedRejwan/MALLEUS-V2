# MALLEUS V2 — Upgrade Roadmap (priority order)

Baseline: X-BONE headline recipe (Swin-T 320px, CVA fusion, MURA val AUC 0.8953, F1 78.78%, ADR 0.910).

**Research base (2026-11-14):** `docs/research/SOTA_LANDSCAPE_2026.md` (evidence-based survey),
`docs/research/GAP_ANALYSIS_AND_V2_TARGETS.md` (novelty claims C1–C6), `docs/research/DEVELOPMENT_BLUEPRINT.md`
(engineering spec + experiment matrix + GPU budget). Blueprint sections govern implementation detail.

## Sprint 1 — Clean-room core (foundation)
1.1 Data layer: MURA study loader (patient-level, view padding + mask), FracAtlas loader WITH bbox supervision, unified splits (train / val / carved held-out test — frozen threshold policy).
1.2 Model layer: hierarchical Swin backbone + multi-view fusion module (CVA-evolved: attention pooling across views + spatial-preserving attention map), classification head, **supervised** localization head (bbox regression + IoU aux), typing head (7 anatomy classes).
1.3 Engine: focal loss + OHEM schedule, warmup-cosine with LLRD, PCGrad, EMA, SWA, AMP, early stop — feature-equivalent to the proven headline recipe (reimplemented from spec, not copied).
1.4 Eval harness: reconciled metrics (single code path), per-anatomy tables, group sens/spec + ADR parity with paper conventions, ROC/CM generation.
**Exit gate:** reproduced AUC within ±0.01 of 0.8953-class performance on MURA val, held-out test reported alongside.

## Sprint 2 — Supervised localization + XAI audit
2.1 FracAtlas bboxes → localization supervision; per-view anchor proposal.
2.2 Quantitative faithfulness: pointing game, mask-IoU, energy-based, recall@k on FracAtlas GT boxes (N ≥ 50), reported with Wilson CIs.
2.3 Score-CAM-style explanations + report overlays.
**Exit gate:** localization mAP/IoU numbers + XAI faithfulness table — the two items reviewers said were missing, now real supervised features.

## Sprint 3 — Performance ceiling
3.1 512px pipeline (mixed-resolution augmentation schedule), Swin-B option.
3.2 TTA (rot/flip ensemble) + multi-seed weight averaging.
3.3 Baseline sweep: ResNet18/50, DenseNet121, ViT-T under identical conditions (needed both as evidence and as the comparison table).
3.4 Foundation-model comparison row: MedGemma-class encoder + adapter (arXiv:2511.05600 protocol) under identical splits/τ policy.
3.5 External validation: GRAZPEDWRI-DX wrist subset, zero-shot eval (study-level AUC + loc mAP vs their 67,771 objects; no domain training).
**Exit gate:** headline table: MALLEUS vs baselines vs X-BONE-baseline; FM comparison row; cross-dataset table.

## Sprint 4 — Clinical product shell
4.1 FastAPI service: DICOM/study ingest → predictions + heatmap overlays + JSON report.
4.2 Report renderer: per-anatomy verdicts, confidence, heatmap crops, ADR/fairness footnote.
4.3 Deployment packaging (Docker), model card.
**Exit gate:** end-to-end demo: upload study → PDF/HTML report. This demo is the monetization artifact.

## Sprint 5 — V2 paper
5.1 New results: supervised loc + external validation + XAI metrics + baselines.
5.2 Target venue class: mid-tier engineering/medical imaging journal or strong conference (decide at Sprint 3 exit).
5.3 Authorship per agreement doc.

## V2.1 evaluation expansion — implemented 2026-11-30
- Strict study-level prediction contract and observed-metadata subgroup/intersectional audits with bootstrap CIs, worst-group analysis, and explicit missing/non-estimable states.
- Calibration suite: Brier, log loss, ECE/MCE, calibration regression, reliability diagrams, validation-only temperature scaling.
- Deterministic noise robustness for generic predictors and direct multi-view MALLEUS checkpoints.
- Shared-path ablations and baseline orchestration with per-seed and mean±SD tables.
- Paired bootstrap, DeLong, exact McNemar, paired seed tests, Wilcoxon fallback, effect sizes, and Holm correction.
- Reconciled CSV/JSON/Markdown/HTML reports and synthetic verification fixtures.
- Implementation record: `docs/decisions/2026-11-30-evaluation-framework.md`. Clinical performance gates remain open until real-data runs complete.

## Constraints carried from the camera-ready audit
- Never compare across training protocols (matched-protocol claims only).
- Threshold selection always declared; frozen on held-out.
- Fairness: ADR (declared as non-EEOC) + group sens/spec.
- Multi-seed reporting everywhere (≥3 seeds).
