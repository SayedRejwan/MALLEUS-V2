# MALLEUS — Provenance Ledger (append-only)

Rule: every material input to this repository gets a line here. Nothing undocumented enters.

| Date | Item | Source | Status |
|---|---|---|---|
| 2026-11-14 | Architecture concepts (hierarchical Swin + cross-view attention + multi-task heads + PCGrad + prior injection) | Rejwan's own accepted paper: X-BONE (ICRPSET, IEEE 2026) — cited as prior art | clean: own work |
| 2026-11-14 | Headline training recipe knowledge (LLRD mults, OHEM/EMA/SWA schedule, focal params, τ=0.563 protocol) | Rejwan's own engineering (XBone/src/config.py, train.py — authored solely by Rejwan) | clean: own work |
| 2026-11-14 | MURA dataset | Rajpurkar et al., arXiv 1712.06957 — open dataset (verify + keep original license with data) | clean: open license |
| 2026-11-14 | FracAtlas dataset | Abedeen et al., Sci. Data 2023 — open dataset (verify license on use) | clean: open license |
| 2026-11-14 | Prior-team artifacts | NONE used by instruction of the owner. No files, code, weights, or documents from any prior collaboration enter this repo | enforced |

**Clean-room rule:** implementations are written from specifications (this ledger + roadmap + paper text), never
by copying files from other codebases. Any exception requires an Owner-signed ledger entry describing exactly
what, from whom, and under what license.
