# MALLEUS — Explainable Multi-View Fracture Detection and Reporting

> **Provenance statement:** MALLEUS is an independent, clean-room implementation created and owned by Sayed Rejwan.
> It extends concepts from the prior publication: *"X-BONE: An Explainable Multi-Task Framework for Musculoskeletal
> Fracture Detection via Cross-View Attention and Hierarchical Swin Transformer"* (ICRPSET, IEEE, accepted 2026 — cited as prior art).
> No code, assets, or documents from any prior collaboration are reused here. The implementation is rebuilt from the
> architect's specification. Architecture design, code, and training methodology: Sayed Rejwan.

**License:** Proprietary (default) — switch to MIT/Apache-2 only by owner decision.
**Ownership:** Sayed Rejwan (sole).

## What MALLEUS does
Multi-view radiograph analysis → study-level fracture detection + supervised localization + morphological typing,
with quantitatively audited explainability (pointing game / mask-IoU / energy measures) and a clinical report layer.

## V2 upgrade ladder (from the ICRPSET baseline)
See `docs/V2_UPGRADE_ROADMAP.md` for the prioritized build order.

## Repository layout
```
src/
  models/       # backbone, fusion, heads  (clean-room implementation)
  data/         # MURA loader, FracAtlas loader (bbox supervision), splits
  engine/       # loss, optimizers, schedules, eval
  product/      # FastAPI service, DICOM ingestion, report renderer
scripts/        # train / eval / ablation / cam-eval entrypoints
tests/          # unit + data-integrity tests
docs/           # roadmap, provenance, decisions
```

## Team rules (binding for any collaborator)
Read and sign `CONTRIBUTION_AGREEMENT.md` before the first commit. All rights assign to the owner unless a written
addendum says otherwise. Author order on publications is fixed in advance. No forks, no mirrors, no model-weight
redistribution without written owner approval.
