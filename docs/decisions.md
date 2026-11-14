# Decision log

One entry per decision that changes the protocol, the model or the experiment matrix.
`scripts/evaluate.py --split test` looks for a line starting with `DESIGN FREEZE` below.

| Date | Decision | Evidence (run IDs / val numbers) | Owner |
|---|---|---|---|
| | | | |
| 2026-11-14 | TV4 phase-1 integration preserves the repository's proposed unseen primary endpoint and clean/seen selection rule; no protocol freeze is declared | docs/experiment_plan.md; evaluation software fixtures only | TV4 |
| 2026-11-14 | Environment pinned: Python 3.14, torch 2.14.1+cu126, torchvision 0.29.1+cu126 (`requirements-lock.txt`). cu126 rather than cu130 so the same build runs on Kaggle P100/T4. | `results/env/smoke_nvidia_geforce_rtx_2050.json` (14/14 checks) | TV3 |
| 2026-11-14 | Keep batch 32/view on 4 GB GPUs: 2 views + AMP peaks at 1.26 GB, ~354 img/s train, ~1130 img/s eval (synthetic data, RTX 2050). | same | TV3 |

<!-- Example:
| 2026-11-24 | DESIGN FREEZE: P with leave-one-out agreement, lambda=4, suite v1 (fingerprint ab12...) | runs/B2_seed42, runs/A2_seed42, runs/P_seed42 eval_val.json | TV1+TV4 |
-->
