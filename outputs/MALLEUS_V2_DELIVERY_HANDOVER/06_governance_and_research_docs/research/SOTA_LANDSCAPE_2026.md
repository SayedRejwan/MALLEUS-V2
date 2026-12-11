# MALLEUS V2 — SOTA Landscape Survey (evidence-based)

Date: 2026-11-14 | Method: programmatic literature retrieval (arXiv API + OpenAlex), 283 unique works,
16 topical OpenAlex queries + 10 arXiv queries. Raw corpus: `C:\Users\USERAS\AppData\Local\hermes\cache\scratch\malleus_research\`.
Citation law (research-paper-writing skill): every number below traces to a fetched abstract; unverified
citations are marked `[CITATION NEEDED]`. No cross-protocol comparisons (X-BONE camera-ready lesson, binding).

---

## 1. Task landscape

MALLEUS operates on three stacked tasks that the field usually solves separately:

- T1. Study-level abnormality **classification** (multi-view → one verdict) — MURA line of work.
- T2. Fracture **detection/localization** (bbox regression) — GRAZPEDWRI-DX / FracAtlas line (YOLO family, one-view detectors).
- T3. **Audited explainability** — Score-CAM/CAM family with quantitative faithfulness metrics (pointing game, IoU, energy).

Nobody in the retrieved corpus does all three in one patient-level, multi-view, multi-anatomy system
with audited XAI + a report layer. FRAC-MAS (below) is the closest agentic competitor but is an
ensemble-of-detectors + LLM pipeline, not a multi-view architecture. This is MALLEUS's space.

## 2. Datasets (verified composition)

| Dataset | Verified contents | Source |
|---|---|---|
| **MURA** | 40,561 images / 14,863 studies, 7 anatomies, radiologist-labeled normal/abnormal; official validation = 1,199 studies; separate 207-study test set with 6 Stanford radiologists (majority-of-3 gold standard) | Rajpurkar et al., arXiv:1712.06957 |
| **FracAtlas** | 4,083 X-rays from 3 Bangladeshi hospitals; 717 images / 922 fracture instances annotated for classification + localization (bbox) + segmentation (mask) by 2 radiologists + 1 orthopedist | Abedeen et al., Sci Data 2023, doi:10.1038/s41597-023-02432-4 |
| **GRAZPEDWRI-DX** | 6,091 patients / 10,643 studies / 20,327 images (PA + lateral), 74,459 image tags, 67,771 labeled objects (bboxes, lines, polygons: fractures, periosteal reactions); 16-bit PNG, de-identified | Ebner et al., Sci Data 2022, doi:10.1038/s41597-022-01328-z |

Local assets (verified on disk 2026-11-14): MURA-v1.1 at `G:\Downloads\archive\MURA-v1.1`;
FracAtlas at `F:\02_AI_ML\Bones Project\datasets\FracAtlas`. GRAZPEDWRI-DX not yet downloaded — required for
external validation (Sprint 3): https://doi.org/10.1038/s41597-022-01328-z.

## 3. MURA classification SOTA (T1)

| Work | Split | Number | Note |
|---|---|---|---|
| MuraNet (DenseNet-169), Rajpurkar et al. 2017 | 207-study TEST (radiologist gold std) | AUROC 0.929, op-point sens 0.815 / spec 0.887 | arXiv:1712.06957. **Test-set number — never compare against MURA-valid numbers.** |
| X-BONE (baseline of this project) | official 1,199-study VALID | AUC 0.8953, F1 78.78%, τ=0.563 | ICRPSET 2026 (prior art, own work) |
| MedGemma-based classifier (SigLIP vision encoder + MLP head) | MURA | claims to exceed conventional CNN/autoencoder metrics; **no AUC printed in abstract** | arXiv:2511.05600 (2025) — qualitative claim only; must be reproduced under our protocol before quoting |
| Leakage-aware elbow study | MURA elbow, patient-level, leakage-aware protocol | raw-input DenseNet121 baseline AUROC/PR-AUC + ECE/Brier reported; learned preprocessing gave only modest, config-dependent gains | arXiv:2606.31348 (2026) |
| Self-taught semi-supervised anomaly detection (upper limb) | MURA upper-limb | task-agnostic anomaly detection, outperforms supervised on rare shifts | arXiv:2102.09895 |

Protocol discipline (binding): MURA-valid vs MURA-test numbers are different protocols. All MALLEUS claims
quote split + threshold policy. X-BONE 0.8953 is the valid-set reference; 0.929 is a test-set number from a
different dataset partition with a different gold standard. They are never placed in one comparison.

## 4. Fracture detection SOTA ladder (T2)

### GRAZPEDWRI-DX (mAP numbers exactly as printed in each paper's abstract)

| Work | Metric | Value | Source |
|---|---|---|---|
| YOLOv8 baseline | mAP50 | 63.58% (63.6%) | arXiv:2407.03163 / arXiv:2409.18826 |
| YOLOv8 + augmentation (Yildirim et al.) | mAP50 | 0.638 (vs YOLOv7 0.634) | Sci Rep 2023, doi:10.1038/s41598-023-47460-7 |
| YOLOv9 (Ju et al.) | mAP50-95 | 43.73% (from 42.16%) | Electron. Lett. 2024, doi:10.1049/ell2.13248; arXiv:2403.11249 |
| YOLOv10 + dual label assignment | mAP50-95 | 51.9% (claims YOLOv9 at 43.3%) | arXiv:2407.15689 |
| YOLOv8-GC (Global Context block) | mAP50 | 66.32% | arXiv:2407.03163 |
| YOLOv8-ResCBAM | mAP50 | 65.8% | arXiv:2409.18826 |
| FCE-YOLOv8 (SE module variant) | mAP50 | **67.07% (current printed ceiling)** | arXiv:2410.01031 |
| Fracture-YOLO (CRSelector + Scale-Aware heads) | mAP50 / mAP50-95 | +4 / +3 over baseline (SOTA claim) | arXiv:2509.23408 |
| FracDetNet (dual-focus attention + multi-scale calibration) | mAP50-95 / mAP50 | 40.0% (+7.5%) / 63.9% (+4.2%) | arXiv:2509.23416 |
| G-YOLOv11 (lightweight) | — | efficiency-focused | arXiv:2501.00647 |
| First object-detection study on the dataset | — | — | Mathematics 2022, doi:10.3390/math10162939 |

CAUTION: these papers use different splits, augmentation, and label schemas of the same dataset; the
ladder is NOT a controlled comparison (YOLOv10's 51.9 mAP50-95 vs YOLOv9's 43.3/43.7 is a protocol
mismatch red flag of exactly the kind ICRPSET reviewers caught in X-BONE). For MALLEUS: build our own
matched-protocol ladder on FracAtlas (train MURA, eval FracAtlas) + optionally GRAZPEDWRI-DX
zero-shot/cross-domain, and state protocol per row.

### FracAtlas-specific detection work
- YOLO V10 hyperparameter/augmentation study (unsharp masking + CLAHE): Sci Rep 2025, doi:10.1038/s41598-025-93505-4.
- Improved YOLOv7 whole-body fractures: Biomed. Signal Process. Control 2024 (c=62).
- Upper-extremity fracture AI review (background for related-work): Artif. Intell. Rev. 2025 (c=17).

## 5. Foundation models (the 2025-26 axis X-BONE never faced)

- **SKELEX** — large-scale MSK radiograph foundation model, SSL on 1.2M diverse images; evaluated on 12
  downstream tasks; generally outperforms baselines in fracture detection, OA grading, bone tumors;
  zero-shot abnormality localization via error maps. arXiv:2602.03076 (2026). **Direct competitor for
  the "general MSK model" claim and a potential pretrained backbone for MALLEUS.**
- **MedGemma** vision encoder (SigLIP-derived) + light heads — used for MURA abnormality (arXiv:2511.05600).
- CheXWorld — self-supervised world model for radiograph representation learning (chest): arXiv:2504.13820.
- Adapter/embedding comparison across 7 foundation models for radiograph classification (DenseNet121,
  BiomedCLIP, MedImageInsight, Rad-DINO, CXR-Foundation...): arXiv:2505.10823 (2025).
- Parameter-efficient fine-tuning advances medical vision foundation models: arXiv 2024 (in corpus).

Implication: MALLEUS V2 must include a **foundation-model reference experiment** (MedGemma/SKELEX-class
encoder + adapter vs our hierarchical Swin) or reviewers will ask why not. Two viable positions:
(a) task-specific multi-view architecture beats general single-image encoders on study-level decisions;
(b) hybrid: FM init for the backbone. Decide at Sprint 3 with data.

## 6. Multi-view / fusion (MALLEUS's core differentiator)

- PulmoSight-XAI (2026): multi-view attention ensemble + gradient-boosting meta-learner for chest —
  closest architectural analogy in the corpus (chest, multi-label): arXiv:2607.04478.
- Retrieval-grounded multi-view reasoning for report generation (RG-MVR, 2026): arXiv:2611.09993.
- X-BONE CVA (prior art, own work): cross-view attention for study-level fusion, valid-set AUC 0.8953.
- The retrieved corpus contains NO multi-view study-level fracture system with supervised localization
  + audited XAI. MALLEUS V2's CVA evolution (attention pooling across views + spatial-preserving attention
  map) remains novel if paired with the localization supervision and the XAI audit.

## 7. Audited explainability (T3) — the quantitative XAI gap

- Score-CAM (gradient-free, weight-by-forward-score): arXiv:1910.01279. Outperforms gradient CAMs on
  recognition/localization tasks and passes sanity checks — the right method for X-BONE's audit, keep.
- Grad-CAM (gradient-based reference): IJCV 2019 (c=8260 in OpenAlex).
- Pointing game metric origin: Zhang et al., "Top-down Neural Attention by Weighting Backward Passes"
  (ECCV 2018) — `[CITATION NEEDED: exact arXiv ID not programmatically verified this session; verify via
  Semantic Scholar before camera-ready]`. The metric itself is implemented in the prior project's
  cam_evaluation.py (pointing game / IoU / energy / recall@k — own code, provenance-clean).
- Medical XAI surveys for framing: IEEE TNNLS "Toward Medical XAI" 2020 (c=2933); MedIA 2022 XAI in
  medical image analysis (c=1513); Info Fusion 2019 XAI concepts (c=12598).
- Hidden stratification (Oakden-Rayner et al., ACM CHIL 2020, doi:10.1145/3368555.3384468): overall
  metrics hide clinically meaningful subset failures — the formal justification for MALLEUS per-anatomy
  ADR + group sens/spec reporting.

No retrieved fracture paper reports pointing-game/mask-IoU/energy/recall@k with Wilson CIs on ≥50 studies.
Sprint 2's XAI audit table is a publishable first in this subfield.

## 8. Report generation + clinical deployment (Sprint 4 evidence base)

- **FRAC-MAS** (arXiv:2608.28662, 2026): agentic fracture diagnosis — 4-model stacked ensemble + conformal
  prediction; multi-agent critic auto-confirms 86.6% of cases, escalates the rest; patient-friendly reports
  preferred over Llama/MedGemma/Gemini outputs. Precedent for **conformal prediction + escalation** in
  MALLEUS's report layer (safety wrapper around study-level verdicts).
- JAMA Netw Open 2025 (doi:10.1001/jamanetworkopen.2025.13921): prospective cohort of workflow-integrated
  generative draft reporting for plain radiographs — efficiency + accuracy + unexpected-findings detection.
  Clinical evidence that a radiograph report layer is a real product category.
- JAMA Netw Open 2023 (doi:10.1001/jamanetworkopen.2023.36100): generative AI chest ED reports (500 encounters).
- Eur Radiol 2026 (doi:10.1007/s00330-026-12648-8): 5 VLMs (AIRead, Lingshu, MAIRA-2, MedGemma, MedVersa)
  benchmarked vs radiologists on RADPEER / hallucination / clarity — the report-quality evaluation recipe.
- RRG methods for the report head (2026): RG-MVR (arXiv:2611.09993), AR-RRG (arXiv:2611.01529),
  TransXplainRRG, Diagnostic Loss, RadRef (all in corpus).

## 9. Evaluation hygiene + reporting standards (Sprint 5 paper armor)

- Leakage-aware patient-level evaluation + calibration reporting (AUROC, PR-AUC, ECE, Brier) on MURA elbow:
  arXiv:2606.31348 — adopt patient-level splits + ECE/Brier into the MALLEUS eval harness.
- TRIPOD+AI (BMJ 2024, doi — in corpus, c=6505): reporting standard for prediction models.
- FUTURE-AI (BMJ 2025, c=1189): international consensus for trustworthy deployable clinical AI —
  model-card and deployment checklist.
- CONSORT-AI (Nat Med 2020) and DECIDE-AI (Nat Med 2022): for any prospective evaluation claim.
- Algorithmic fairness in medical AI (Nat BME 2022, c=967): framing for ADR (non-EEOC disclaimer discipline
  carried from camera-ready).

## 10. SOTA targets per axis (what "SOTA-level" means for MALLEUS V2)

| Axis | Field reference (verified) | MALLEUS V2 target |
|---|---|---|
| MURA valid study-level AUC | X-BONE 0.8953 (own prior art) | ≥ 0.90 via matched-protocol multi-seed + TTA + 512px schedule; report 3-seed mean±sd + held-out test |
| Localization | GRAZPEDWRI ladder: mAP50 67.07 (FCE-SE), mAP50-95 51.9 (YOLOv10); FracAtlas YOLO-V10 study exists | Aux localization head on FracAtlas bboxes (922 instances): mAP50 ≥ 0.55 with matched-protocol YOLOv8 reference row; never cross-quote the GRAZ ladder as ours |
| XAI audit | No fracture paper found with pointing-game/mask-IoU/energy/recall@k + CI | Full faithfulness table, N ≥ 50, Wilson 95% CI — first-in-subfield claim |
| External validation | Reviewer requirement (R3) + leakage-aware precedent | Cross-dataset eval: train MURA+FracAtlas → zero-shot on GRAZPEDWRI-DX wrist subset |
| Foundation-model axis | SKELEX (2602.03076), MedGemma (2511.05600) | One comparison row: FM-encoder + adapter vs hierarchical Swin under identical protocol |
| Calibration | ECE/Brier precedent (2606.31348) | Report ECE + Brier at frozen τ; patient-level splits everywhere |
| Report layer | FRAC-MAS conformal+escalation; JAMA product evidence | Template-grounded report + conformal confidence + escalation policy |
| Protocol hygiene | X-BONE camera-ready lesson + hidden stratification (CHIL 2020) | ≥3 seeds, frozen thresholds, per-anatomy tables, TRIPOD+AI checklist |

Every target above is falsifiable by the Sprint exit gates in `DEVELOPMENT_BLUEPRINT.md`.
