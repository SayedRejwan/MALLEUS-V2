# MALLEUS V2 — Gap Analysis & Novelty Targets

Date: 2026-11-14 | Input: `SOTA_LANDSCAPE_2026.md` (evidence-based) + ICRPSET reviewer decode
(`F:\02_AI_ML\Bones Project\ICRPSET_Camera_Ready\CAMERA_READY_PLAN.md`) + headline recipe spec
(XBone/src/config.py — own work, provenance-clean per `docs/PROVENANCE.md`).

## 1. Where X-BONE stands today (locked numbers)

MURA official valid (1,199 studies): AUC 0.8953 | F1 78.78% | Acc 83.24% | Prec 91.20% | Recall 69.33% |
ADR 0.910 | τ=0.563 (Youden). Architecture: hierarchical Swin-T 320px + CVA fusion + 3 heads
(cls / loc / type-7) + Score-CAM. Multi-task weights ALPHA=1.0, BETA=0.0 (MURA has no boxes),
GAMMA=0.5 (path-encoded anatomy labels).

Known weaknesses (from the 3-reviewer decode — all converging on protocol provenance):
1. Fusion ablation compared cross-protocol numbers (0.8953 headline vs 0.4428/0.5668/0.6736
   under-trained ablation protocol) — matched-protocol rerun in flight (parity runner,
   seeds 43/44/45).
2. Loc + type heads unsupervised on MURA study-level labels → claims not defensible.
3. XAI = 7-study qualitative Score-CAM audit; no quantitative faithfulness metrics.
4. No held-out test split; threshold selection not declared as val-derived.
5. DIR (now ADR) fairness metric non-standard; group sens/spec missing.
6. No baseline comparison under identical conditions; no external validation.

## 2. Gap table → V2 novelty claims

| # | Field gap (evidence) | X-BONE status | MALLEUS V2 answer | Publishable claim |
|---|---|---|---|---|
| G1 | No multi-view study-level fracture system with supervised localization in the retrieved corpus (see landscape §1, §6) | loc head unsupervised (BETA=0) | FracAtlas bbox supervision (922 instances) wired into the multi-view architecture: per-view anchor proposals + GIoU aux loss, joint with study-level cls | "First multi-view study-level MSK abnormality system with supervised fracture localization across 7 anatomies" |
| G2 | No fracture paper reports quantitative XAI faithfulness with CIs (landscape §7) | 7-study qualitative CAM | Pointing game, mask-IoU (FracAtlas masks), energy fraction, recall@k — N ≥ 50, Wilson 95% CI, per-anatomy breakdown | "Quantitatively audited explainability, first-in-subfield faithfulness table" |
| G3 | External validation absent in nearly all MURA papers (reviewer R3) | none | Train MURA+FracAtlas → zero-shot/cross-dataset eval on GRAZPEDWRI-DX wrist subset (20,327 images, 67,771 objects) | "Cross-dataset generalization evidence" |
| G4 | Foundation models arrived in MSK (SKELEX 1.2M SSL, arXiv:2602.03076; MedGemma MURA, arXiv:2511.05600) — 2025/26 papers will be judged against them | n/a | Matched-protocol reference run: FM-encoder (MedGemma-class) + adapter vs hierarchical Swin. Optional: SKELEX-style init if weights usable under license | "Task-specific multi-view architecture vs general single-view FM — honest comparison" |
| G5 | Calibration + patient-level leakage-aware protocol is the new evaluation bar (arXiv:2606.31348) | not reported | Patient-level splits (no patient in >1 split), ECE + Brier at frozen τ, PR-AUC alongside AUC | "Leakage-aware patient-level evaluation with calibration reporting" |
| G6 | Hidden stratification drives clinically meaningful subset failures (ACM CHIL 2020) | ADR only | Per-anatomy sens/spec + ADR + worst-subset analysis (lowest-AUC anatomy explicitly discussed) | "Subgroup-transparent reporting" |
| G7 | Clinical safety = conformal prediction + escalation (FRAC-MAS, arXiv:2608.28662); report layer is a proven product category (JAMA Netw Open 2025) | dashboard, no safety wrapper | Report layer with conformal confidence sets + escalation policy for uncertain studies | "Deployment-grade triage artifact" |
| G8 | Protocol hygiene: matched-protocol claims, frozen thresholds, multi-seed (the exact ICRPSET lesson) | violated in v1 ablation | Institutionalized: every table carries protocol row; ≥3 seeds mean±sd; thresholds frozen on held-out before test | Reviewer-proof evidence discipline |
| G9 | GRAZPEDWRI detection ladder exists (63.58→67.07 mAP50) but with protocol chaos across papers | n/a | MALLEUS never quotes the ladder as comparable; runs its own YOLOv8 matched-protocol reference on FracAtlas | Controlled comparison only |

## 3. One-sentence contribution (paper spine)

"MALLEUS is a multi-view, multi-anatomy musculoskeletal radiograph system that jointly performs
study-level abnormality classification, supervised fracture localization, and morphological typing
with quantitatively audited explainability (pointing-game / mask-IoU / energy / recall@k with
Wilson CIs), validated patient-level and cross-dataset, with a conformal-calibrated clinical report
layer — every claim matched-protocol and multi-seed."

Falsifiable sub-claims, each mapped to a Sprint exit gate:
- C1 (Sprint 1): clean-room core reproduces the headline recipe class (AUC within ±0.01 of 0.8953 on
  MURA valid, same protocol), then exceeds it (target ≥ 0.90 with TTA/multi-seed/512px).
- C2 (Sprint 2): supervised localization on FracAtlas reaches aux-head mAP50 ≥ 0.55 with the
  matched-protocol YOLOv8 reference row under it.
- C3 (Sprint 2): XAI faithfulness table with N ≥ 50, CIs, beating chance baselines.
- C4 (Sprint 3): cross-dataset generalization on GRAZPEDWRI-DX wrist (AUC + loc mAP reported,
  no domain-specific training).
- C5 (Sprint 3): FM comparison row (MedGemma-class encoder + adapter) under identical protocol.
- C6 (Sprint 4): end-to-end study → report with conformal confidence + escalation demo.

## 4. What V2 will NOT claim (discipline list)

- No cross-protocol AUC comparisons (0.929 test-set vs 0.8953 valid never in one table).
- No SOTA-by-ladder-quoting (GRAZPEDWRI mAP ladder is protocol-chaotic; only our own matched runs count).
- No "beats radiologists" claims (MURA radiologist comparison belongs to Rajpurkar's test set only).
- No EEOC-statute fairness claims (ADR stays a descriptive disparity ratio with the non-EEOC disclaimer).
- No unsupervised-head performance claims (loc/type heads only claimed when supervised, or explicitly
  labeled auxiliary/zero-weight).
