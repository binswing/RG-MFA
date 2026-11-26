# TV3 Phase 2: training pipeline and baselines

- **Date:** 26 November 2026. **Owner:** TV3. **Branch:** `tv3/phase2-training` (from master `61f367b`).
- **Plan, phase 2:** train the plain ResNet-18 (B0), implement corruption augmentation (B1) and the
  consistency loss (B2). Deliverables: `train.py`, `losses.py`, baseline checkpoints.

## Implemented

| File | What it does |
| --- | --- |
| `rgmfa/losses.py` | `ce_two_view` = mean CE of both views; `js_consistency` = Jensen–Shannon divergence in float32 (finite for fp16 and extreme logits, 0 ≤ JS ≤ ln 2); `total_loss` = CE + λ·JS. λ = 0 gives exactly B1's loss, and JS is still logged. |
| `rgmfa/utils/config.py` | `load_config(path, overrides)`: `_base_` chain, deep merge, `section.key=value` overrides (unknown keys are errors), cycle detection. |
| `rgmfa/engine/trainer.py` | `train(cfg, seed, run_dir)`: AdamW with backbone and head groups, warm-up then cosine per step, AMP, grad accumulation, two-view batches (clean and corrupted in one forward pass). Validates every epoch on clean val plus nine seen conditions through TV4's `evaluate_model` / `evaluate_predictions`, so `best.pt` is chosen by the same `selection_score` as the reports. Writes `config.yaml`, `meta.json`, `log.csv`, `last.pt` and `best.pt`. Resumes exactly. Logs gate weights and agreement for gated models. |
| `scripts/train.py` | CLI. Run folder `<name>_seed<N>` or, with `--variant`, `<name>_<variant>_seed<N>`, the names TV4's report expects. |
| `scripts/run_matrix.py` | Configs × seeds: train (resumes), then `evaluate.py --checkpoint best.pt --split val`. Skips finished runs. |

Checkpoints hold plain Python types and tensors only, so `torch.load(weights_only=True)` and TV4's
`load_checkpoint` read them. `best.pt` = {state_dict, config (resolved, with `seed` and `run_id`), meta, epoch, best_val}.

## Verification

- `tests/test_losses.py` (4) and `tests/test_trainer.py` (7) pass on CPU with synthetic data. The trainer tests:
  - B0 trains, logs and produces a checkpoint that TV4's evaluator loads.
  - A B2 run interrupted after epoch 1 and resumed ends with **bit-identical weights** to an uninterrupted run.
  - P logs gates (they sum to 1) and agreement.
  - Validation batches never mix conditions.
  - The LR schedule warms up and decays as specified.
  - Configs merge and reject typos.
- Full suite: 122 passed (the real-data dataset test runs now that the images are downloaded).
- Real data on an RTX 2050 (4 GB), AMP, batch 32 per view. **Software checks only:** one epoch on a 5–10 % train subset
  with full validation. These are not results.

| Run | Train subset | Workers | Epoch time | Train img/s | Peak GPU | Val clean / seen |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 5 % | 4 | 139 s | (too short to measure) | 0.70 GiB | 0.359 / 0.280 |
| B2 (λ = 4) | 10 % | 2 | 157 s | 279 (both views) | 0.93 GiB | 0.548 / 0.490 |
| P | 10 % | 4 | 118 s | 256 (both views) | 0.95 GiB | 0.572 / 0.513 |

Validation of the 62,960 clean+seen inferences takes about 2 minutes per epoch and dominates short epochs.

## B0 seed 42

Full run (25 epochs) in progress. Results will be added here with `runs/B0_seed42/` (config, log, meta, val evaluation).

## Findings for the team

1. **Windows memory.** Each DataLoader worker loads PyTorch and CUDA and commits ≈1.2 GB (measured 1.16–1.21 GB).
   With 4 workers the 16 GB laptop had 0.9 GB of commit left, and runs crashed ("DataLoader worker exited unexpectedly",
   "bad allocation"). Local runs use `--set data.num_workers=2` (decision log). Linux/Kaggle workers fork and are not affected.
2. **P's gate collapses to layer 4 early (TV1).** In the one-epoch P check the mean gate was
   [0.000, 0.001, 0.999] for layer2/3/4, and agreement had mean ≈0.001 (SD 0.094). If a full run stays like this,
   A2 and P behave like the layer4-only control A0, and A2 vs P cannot test agreement (protocol §5, agreement check).
   Check the full-run `log.csv` columns `gate_l*` / `agreement_*`. Options for TV1, a method decision not made here:
   - initialise the gate's last layer to zero (uniform start);
   - add a gate-entropy term;
   - use a lower learning rate for the gate.
3. **Suite fingerprint differs between machines.** `verify_data.py` on this laptop gives
   `415b41fe…5d62`; TV2's notes recorded `6e865bd0…9697` before Pillow/OpenCV were pinned. Everyone should run
   `pip install -e .` (pinned versions), then `python scripts/verify_data.py`, and compare before the fingerprint is written at the freeze.

## Next (phase 3)

- Train B1 and B2 at seed 42, the λ grid (`B2_lam1_seed42`, `B2_lam12_seed42`), then A1, A2 and P.
  On this laptop expect ≈1.9 h per two-view run (≈2.3 min training + ≈2.2 min validation per epoch, 25 epochs).
- Share checkpoints: a storage URL and SHA256 per `best.pt` are still needed (weights are git-ignored).
