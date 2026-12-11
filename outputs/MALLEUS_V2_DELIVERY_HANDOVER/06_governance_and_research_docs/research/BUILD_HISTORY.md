# Build history

| Date | Project | Task | Outcome | Verification |
|---|---|---|---|---|
| 2026-11-30 | MALLEUS-V2 | V2.1 subgroup, robustness, calibration, ablation, baseline, statistical evaluation framework | success: implementation and synthetic verification | pytest suite, Ruff, installed CLI evaluation/comparison/robustness, real checkpoint training smoke; clinical performance unmeasured |
| 2026-11-30 | MALLEUS-V2 | Epoch-level checkpoint resume and real MURA GPU training preparation | success: atomic last.pt saves/restores model, EMA, optimizer, scheduler, scaler, RNG, history, and dataset fingerprint | 23 tests including simulated interruption/resume; real MURA GPU forward smoke |
