# MALLEUS V2 — Executive Briefing (session 2026-11-14)

For: Sayed Rejwan (owner) | By: NEMU | Status: research phase COMPLETE, Sprint 1 ready
Companion docs: SOTA_LANDSCAPE_2026.md, GAP_ANALYSIS_AND_V2_TARGETS.md, DEVELOPMENT_BLUEPRINT.md,
V2_UPGRADE_ROADMAP.md, PROVENANCE.md (all committed; latest commit 4ad01b3).

---

## PART A — What happened this session

Two work streams, both finished and verified:

A1. NYX rehome (infrastructure). The memory core moved to F:\07_NYX but 31 files still pointed at the
dead F:\DATABASE FOR AI path — including live NEMU-OS code. Found that the old data\memory.db is an
EMPTY HUSK (zero tables); the real DB (59 memories, all of today's publication writes) lives at
F:\07_NYX\00_CORE\memory_core\data\memory.db. Rewired: 5 NEMU-OS modules (_CORE_ROOT -> 00_CORE\memory_core,
where src\nemu actually lives), nemu.yaml DB path, 20+ canon docs/skills/doctrine files, JOB ENGINE path.
Historical logs untouched (append-only). Backups: F:\07_NYX\99_RUNTIME\Logs\path_migration_2026-11-14\.
Verified live: py_compile 5/5, verify_tree.py 77/77 PASS, bridge imports from the new root, yaml parses,
DB resolves. Full record: F:\07_NYX\01_IDENTITY\Memory\Decisions\2026-11-14_nyx-canon-path-sync-hermes.md.

A2. MALLEUS V2 research (the main ask). Programmatic literature retrieval — no hallucinated citations:
arXiv API + OpenAlex, 16 topical + 10 arXiv queries, 283 unique works. Semantic Scholar was 429-blocked
(unauthenticated shared pool), dropped — OpenAlex superseded it. Every number in the deliverables traces
to a fetched abstract; the one citation I could not programmatically verify (pointing-game origin,
Zhang et al. ECCV 2018) is marked [CITATION NEEDED], not guessed.

## PART B — Findings (evidence-linked)

B1. Datasets — verified composition:
- MURA: 40,561 images / 14,863 studies / 7 anatomies (Rajpurkar et al., arXiv:1712.06957). Official
  validation = 1,199 studies; a SEPARATE 207-study test set with 6 Stanford radiologists exists.
- FracAtlas: 4,083 X-rays from 3 Bangladeshi hospitals; 717 images / 922 fracture instances with bbox +
  mask annotations (Sci Data 2023, doi:10.1038/s41597-023-02432-4). On disk at
  F:\02_AI_ML\Bones Project\datasets\FracAtlas.
- GRAZPEDWRI-DX: 6,091 patients / 10,643 studies / 20,327 pediatric wrist images (PA+lateral),
  74,459 tags, 67,771 labeled objects (Sci Data 2022, doi:10.1038/s41597-022-01328-z). NOT yet downloaded
  — required for external validation.

B2. The MURA number trap (protocol discipline). MuraNet's famous 0.929 AUROC is on the 207-study TEST set
with radiologist gold standard. X-BONE's 0.8953 is on the official 1,199-study VALID set. These are
different partitions with different gold standards — never one table. This is exactly the class of error
ICRPSET reviewers caught in the fusion ablation (0.8953 headline vs 0.4428 under-trained ablation run).

B3. Fracture detection SOTA ladder (GRAZPEDWRI-DX, mAP as printed in each paper):
YOLOv8 baseline 63.58 mAP50 -> YOLOv8+aug 63.8 -> ResCBAM 65.8 -> GC 66.32 -> FCE-SE 67.07 (printed
ceiling); mAP50-95: YOLOv9 43.73 -> YOLOv10 claims 51.9. The ladder is protocol-chaotic (splits,
augmentation, label schemas differ per paper) — MALLEUS never quotes it as comparable; it runs its own
matched-protocol references.

B4. The 2025-26 axis X-BONE never faced: foundation models.
- SKELEX (arXiv:2602.03076): MSK foundation model, SSL on 1.2M images, 12 downstream tasks, beats
  baselines in fracture detection, zero-shot abnormality localization. THE direct competitor for the
  "general MSK model" position — and a potential pretrained backbone.
- MedGemma-based MURA classifier (arXiv:2511.05600): FM encoder + MLP, claims to beat CNNs (no AUC
  printed in abstract — qualitative claim only).
Implication: V2 MUST include a foundation-model comparison row or reviewers will ask why not.

B5. Nobody owns the combined space. The corpus contains NO system that does multi-view study-level
fracture classification + supervised localization + quantitatively audited XAI + clinical report layer.
Closest: FRAC-MAS (arXiv:2608.28662) — ensemble of detectors + conformal prediction + multi-agent
critic, 86.6% auto-confirm triage. It is a pipeline, not a multi-view architecture. MALLEUS's claim
space is intact.

B6. XAI audit is an open first. No retrieved fracture paper reports pointing-game / mask-IoU / energy /
recall@k with Wilson CIs on >=50 studies. Sprint 2's faithfulness table is a first-in-subfield result.
Score-CAM (arXiv:1910.01279) is the right method — gradient-free, passes sanity checks.

B7. Evaluation hygiene moved. Leakage-aware patient-level protocols + calibration reporting
(ECE/Brier) is the new bar (arXiv:2606.31348 on MURA elbow). Hidden stratification (ACM CHIL 2020)
formally justifies per-anatomy reporting. Reporting standards for the paper: TRIPOD+AI (BMJ 2024),
FUTURE-AI (BMJ 2025); CONSORT-AI / DECIDE-AI only if prospective claims are made.

B8. Report layer is a proven product category. JAMA Netw Open 2025 prospective study of workflow-integrated
generative draft radiograph reporting (doi:10.1001/jamanetworkopen.2025.13921). FRAC-MAS shows the safety
pattern to copy: conformal confidence + escalation of uncertain cases.

## PART C — The V2 plan (what MALLEUS becomes)

Spine (one sentence): a multi-view, multi-anatomy MSK radiograph system doing study-level classification +
supervised localization + morphological typing, with quantitatively audited explainability, patient-level
and cross-dataset validation, and a conformal-calibrated report layer — every claim matched-protocol
and multi-seed.

Falsifiable claims (each maps to a sprint gate):
- C1 (Sprint 1): clean-room core reproduces the headline class (MURA valid AUC within ±0.01 of 0.8953,
  same protocol), then pushes >= 0.90 with TTA/multi-seed/512px.
- C2 (Sprint 2): supervised localization on FracAtlas (922 instances) reaches aux-head mAP50 >= 0.55,
  with a matched-protocol YOLOv8 reference row.
- C3 (Sprint 2): XAI faithfulness table, N >= 50, Wilson 95% CIs, per anatomy.
- C4 (Sprint 3): zero-shot external validation on GRAZPEDWRI-DX wrist (no domain training).
- C5 (Sprint 3): FM comparison row (MedGemma-class encoder + adapter) under identical protocol.
- C6 (Sprint 4): end-to-end study -> report demo with conformal confidence + escalation.

Sprint gates (full detail in DEVELOPMENT_BLUEPRINT.md):
- Sprint 1 — clean-room core: data layer (MURA patient-level loader + FracAtlas bbox loader + frozen
  patient-level test carve + leakage unit test), model layer (hierarchical Swin-T + CVA-2 fusion:
  attention pooling + spatial-preserving map; cls/loc/type heads), engine (full headline recipe: focal
  0.5/2.0, OHEM 5/10 @ .80/.60, LLRD 0.4/0.6/0.8/1.0 + mults 6/2/4, warmup-cosine, EMA .999, SWA e15,
  PCGrad, AMP, bs1 x accum16), eval harness (single code path: AUC/PR-AUC/F1/sens/spec per anatomy,
  ADR, ECE/Brier). GATE: seed 43 in [0.8853, 0.9053], then 3 seeds + held-out test row.
- Sprint 2 — localization + XAI audit. GATE: loc mAP + faithfulness table (the two items reviewers
  said were missing).
- Sprint 3 — ceiling + evidence: 512px/Swin-B, TTA, baselines under identical protocol, fusion + head
  ablations (parity bug structurally fixed — ablations share train.py code path), FM row, external
  validation. GATE: headline table.
- Sprint 4 — product: FastAPI + DICOM ingest + report renderer + conformal safety + Docker + model
  card (FUTURE-AI/TRIPOD+AI aligned). GATE: upload study -> PDF/HTML report demo (the monetization
  artifact).
- Sprint 5 — paper: venue decided at Sprint 3 exit; claims table maps 1:1 to results; authorship per
  agreement.

Experiment matrix: ~68 runs, ~70-75 GPU-hours total (reference: your seed-43 parity fidelity run
clocked ~1h wall on the local GPU). 2-3 weeks of nights; Kaggle overflow.

## PART D — Decisions locked

D1. Config file is the single truth (v1 drift: paper said 15 epochs/EMA 0.9995/wd 0.01; shipped run was
20/0.999/1e-5 — V2 tables will print commit hash + config dump).
D2. Ablations share the training code path — the v1 root cause (run_ablation.py ran plain AdamW+cosine
without OHEM/EMA/SWA/PCGrad/LLRD) becomes structurally impossible.
D3. Never cross-protocol comparisons (0.929 test vs 0.8953 valid never share a table; GRAZ ladder never
quoted as ours).
D4. Loc/type heads only claimed when supervised (or explicitly auxiliary/zero-weight).
D5. ADR keeps the non-EEOC disclaimer; group sens/spec added.
D6. Clean-room law unchanged: spec -> code, no XBone file copies; every divergence logged in
docs/decisions/.

## PART E — Open items (before/at Sprint 1)

E1. Verify pointing-game origin citation (Zhang et al. ECCV 2018) — [CITATION NEEDED] marker stands until
programmatically confirmed.
E2. Download GRAZPEDWRI-DX (Sci Data 2022, doi:10.1038/s41597-022-01328-z) + verify license.
E3. MedGemma/SKELEX weight licenses — check before the Sprint 3 FM row.
E4. GPU target decision for the matrix (local vs Kaggle overflow) — local ~1h/run makes local viable.
E5. X-BONE camera-ready Stage-1 (CVA seed 43 fidelity) still in your hands per the parity plan —
MALLEUS Sprint 1 gate shares the same reference number.

## PART F — Immediate next actions (on your go)

1. Scaffold src/malleus/ per blueprint §0 (config.py from the locked spec table first).
2. MURA loader + patient-level splits + leakage test (datasets already on disk).
3. CVA-2 fusion + heads, engine with full headline recipe.
4. Seed-43 fidelity run -> gate check against [0.8853, 0.9053].
Everything else (ablations, FracAtlas joint, XAI audit, baselines, FM row, external eval) follows the
matrix in order.
