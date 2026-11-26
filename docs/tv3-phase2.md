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

25 epochs on the full train split (18,900 images) on the RTX 2050: AMP, batch 32, `data.num_workers=2`.
Training took **1.84 GPU-hours**: per epoch, ≈75 s training and ≈190 s validation. Validation is limited by CPU-side decoding
and corruption with 2 workers. The best epoch was **24**, the last one. The numbers below come from `scripts/evaluate.py` on
`best.pt` in fp32: selection 0.82973, against 0.82972 under AMP during training. They are validation only, from one seed.

| Val | Accuracy (%) | Macro-F1 (%) |
| --- | --- | --- |
| Clean | 96.16 | 96.07 |
| Mean of 9 seen conditions | 69.79 | |
| **Selection score** | **0.8297** | |

| Seen family (param) | L1 | L2 | L3 |
| --- | --- | --- | --- |
| gaussian_noise (σ 0.03 / 0.07 / 0.12) | 81.73 | 34.07 | 12.87 |
| gaussian_blur (σ 0.8 / 1.6 / 2.4) | 93.11 | 74.17 | 54.37 |
| jpeg (q 80 / 50 / 20) | 95.97 | 94.98 | 86.85 |

- Seen accuracy peaked at epoch 1 (72.65 %, with clean 90.25 %) and then stayed at 64–70 % while clean rose to 96 %.
  Selection still picked the last epoch, because clean gains outweigh the seen loss.
- The selection score is flat over the last four epochs (0.8274–0.8297). Nothing suggests 25 epochs is too long for B0.
- Committed: `runs/B0_seed42/` config.yaml, meta.json, log.csv, eval_val.json, eval_val_conditions.csv and
  eval_val_per_class.csv. Kept local (git-ignored): `best.pt` (SHA256 `2fa4d395…0696`), `last.pt` and `predictions_val.npz`.
  On Windows these files are written with CRLF, and eval_val.json records the SHA256 of config.yaml and meta.json.
  `.gitattributes` therefore stores `runs/**` byte-exact (`-text`), so those hashes stay valid after a checkout on any OS.
- Provenance: meta.json records `git_commit 61f367b`, dirty, because training started from the working tree before `c765984`
  was committed. Every code file was last modified at 19:22, before the 19:29 start, and `c765984` contains them unchanged.
  The evaluation's `code_dirty: true` comes from the untracked run folder itself (finding 5).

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
4. **Seen severities are unbalanced for B0 (TV2, protocol §2).** The calibration aim is that at each level the three seen
   families cost B0 a similar amount of accuracy. B0's drop from clean (96.16 %), in percentage points:

   | Level | gaussian_noise | gaussian_blur | jpeg |
   | --- | --- | --- | --- |
   | L1 | −14.4 | −3.0 | −0.2 |
   | L2 | −62.1 | −22.0 | −1.2 |
   | L3 | −83.3 | −41.8 | −9.3 |

   JPEG L1 and L2 barely change B0. Noise L3 leaves 12.9 % (chance is 2.2 %), so the seen mean is driven mostly by noise.
   This supports TV2's open item on JPEG levels (candidates around q = 60/30/10), and suggests milder noise levels.
   The decision belongs to TV2 and the team. **Timing matters:** every run picks `best.pt` by the seen val conditions, so
   settle the levels (new suite `version` + decisions.md entry) before the two-view runs. B0 would then need re-evaluation,
   and a retrain if its best epoch should be re-selected under the new suite: only `best.pt` and the epoch-24 `last.pt` are kept.
5. **Dirty flag.** `git status --porcelain` counts untracked files, so a run's own new `runs/<id>/` folder marked its
   evaluation, and every later run, as dirty. Fixed for training: `runlog.git_dirty()` ignores `runs/` and `results/`, still
   catches new untracked code, and has a test. TV4's evaluator (`rgmfa/engine/evaluator.py`, `code_dirty`) has the same line.
   TV4 can call `git_dirty()` there.

## Next (phase 3)

- Train B1 and B2 at seed 42, the λ grid (`B2_lam1_seed42`, `B2_lam12_seed42`), then A1, A2 and P.
  With 2 workers on this laptop, expect ≈2.3 h per two-view run: ≈135 s training (279 img/s, both views) plus ≈190 s
  validation per epoch, as measured in B0, for 25 epochs. That is ≈16 h for B1, B2, the λ grid, A1, A2 and P at seed 42,
  and ≈14 h more for B2, A2 and P at seeds 123 and 2026. Kaggle (4 workers) should be faster.
- Share checkpoints: a storage URL and SHA256 per `best.pt` are still needed (weights are git-ignored).
