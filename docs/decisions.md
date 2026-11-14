# Decision log

One entry per decision that changes the protocol, the model or the experiment matrix.
`scripts/evaluate.py --split test` looks for a line starting with `DESIGN FREEZE` below.

| Date | Decision | Evidence (run IDs / val numbers) | Owner |
|---|---|---|---|
| | | | |
| 2026-11-14 | TV4 phase-1 integration preserves the repository's proposed unseen primary endpoint and clean/seen selection rule; no protocol freeze is declared | docs/experiment_plan.md; evaluation software fixtures only | TV4 |
| 2026-11-14 | Environment pinned: Python 3.14, torch 2.14.1+cu126, torchvision 0.29.1+cu126 (`requirements-lock.txt`). cu126 rather than cu130 so the same build runs on Kaggle P100/T4. | `results/env/smoke_nvidia_geforce_rtx_2050.json` (14/14 checks) | TV3 |
| 2026-11-14 | Keep batch 32/view on 4 GB GPUs: 2 views + AMP peaks at 1.26 GB, ~354 img/s train, ~1130 img/s eval (synthetic data, RTX 2050). | same | TV3 |
| 2026-11-14 | Data source: TorchGeo RESISC45 mirror (HF `isaaccorley/resisc45` @ 883edc0); zip and the three Neumann et al. split lists match TorchGeo's published SHA256. Splits = those lists unchanged (18,900/6,300/6,300; not class-stratified). Committed `data/splits/`; manifest SHA256 `98711fa6…488e`. | `scripts/prepare_splits.py` (rebuild with `--check` is byte-identical); `results/tables/dataset_audit.md` (0 decode failures, 0 hash mismatches) | TV2 |
| 2026-11-15 | Duplicate handling = protocol option "drop the val/test copy": in each cross-split duplicate pair (sha256, or pHash ≤ 4 over flips/rotations with pixel MAE ≤ 10, confirmed visually), exclude the later-split member (train < val < test). This excludes 6 images (4 val, 2 test) → 18,900 / 6,296 / 6,298. Raw images are untouched; `data/splits/exclusions.csv` is applied by `prepare_splits.py`. New manifest SHA256 `8623eb00…a31e` supersedes `98711fa6…488e`. To be confirmed at the 20/11 review. | `results/tables/dataset_audit.md` (0 unresolved), `results/figures/dataset_near_duplicates.png`; a fresh extraction of the pinned zip passes `scripts/verify_data.py` | TV2 |
| 2026-11-15 | Severity calibration split by group (protocol §2, proposed): seen families by PSNR/SSIM + B0 val accuracy; unseen families by PSNR/SSIM + visual check only. The old §2 text ("B0 val accuracy per family × level") required unseen evaluation before the freeze, which §4 and the evaluator forbid. To be confirmed at the 20/11 review. | `docs/protocol.md` §2/§4; `results/tables/corruption_calibration.csv` (no model involved) | TV3 |

<!-- Example:
| 2026-11-24 | DESIGN FREEZE: P with leave-one-out agreement, lambda=4, suite v1 (fingerprint ab12...) | runs/B2_seed42, runs/A2_seed42, runs/P_seed42 eval_val.json | TV1+TV4 |
-->
