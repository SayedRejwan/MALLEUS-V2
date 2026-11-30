# MALLEUS — Provenance Ledger (append-only)

Rule: every material input to this repository gets a line here. Nothing undocumented enters.

| Date | Item | Source | Status |
|---|---|---|---|
| 2026-11-14 | Architecture concepts (hierarchical Swin + cross-view attention + multi-task heads + PCGrad + prior injection) | Rejwan's own accepted paper: X-BONE (ICRPSET, IEEE 2026) — cited as prior art | clean: own work |
| 2026-11-14 | Headline training recipe knowledge (LLRD mults, OHEM/EMA/SWA schedule, focal params, τ=0.563 protocol) | Rejwan's own engineering (XBone/src/config.py, train.py — authored solely by Rejwan) | clean: own work |
| 2026-11-14 | MURA dataset | Rajpurkar et al., arXiv 1712.06957 — open dataset (verify + keep original license with data) | clean: open license |
| 2026-11-14 | FracAtlas dataset | Abedeen et al., Sci. Data 2023 — open dataset (verify license on use) | clean: open license |
| 2026-11-14 | Prior-team artifacts | NONE used by instruction of the owner. No files, code, weights, or documents from any prior collaboration enter this repo | enforced |
| 2026-11-14 | SOTA literature corpus (283 unique works; arXiv API + OpenAlex, programmatic retrieval) | open bibliographic metadata (arXiv IDs + DOIs recorded inline in docs/research/) | clean: open metadata |
| 2026-11-14 | GRAZPEDWRI-DX dataset citation (external eval target) | Ebner et al., Sci Data 2022, doi:10.1038/s41597-022-01328-z — open dataset; verify license + download before Sprint 3 use | clean: open license (verify on use) |
| 2026-11-14 | MedGemma / SKELEX foundation-model comparison protocol | arXiv:2511.05600, arXiv:2602.03076 — cited methods; weights use subject to their licenses (check before Sprint 3 run) | pending license check |

| 2026-11-30 | V2.1 evaluation, robustness, ablation, baseline, and statistical framework | Clean-room implementation from owner-approved build plan and this repository's specifications | clean: original implementation |
| 2026-11-30 | MURA preprocessing, memory-mapped study loader, CUDA/AMP training orchestration, and progress reporting | Clean-room implementation against the public MURA manifests and owner-approved training workflow | clean: original implementation |

**Clean-room rule:** implementations are written from specifications (this ledger + roadmap + paper text), never
by copying files from other codebases. Any exception requires an Owner-signed ledger entry describing exactly
what, from whom, and under what license.
