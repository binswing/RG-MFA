# TV3 Phase 3: pilot runs B1, B2 and P (seed 42)

- **Date:** 30 November 2026. **Owner:** TV3. **Branch:** `tv3/phase3-pilots` (from master `4b84401`).
- **Plan, phase 3 (Giai đoạn 3), TV3:** train B1, B2 and P with one seed and fix gradient, loss, checkpoint and VRAM
  problems. Deliverables: pilot checkpoints and training logs. Phase 3 acceptance: validation results for B0, B1, B2
  and P; A1 and A2 ready for ablation (TV1).
- All runs use the code of master `4b84401` (B2 trained at `94438bc`, which adds no code), with clean trees, suite v2 and
  `train_seen.yaml` v3. Their `meta.json` records both config hashes.

## P gate pilot (3 epochs): the gate collapses to layer4 immediately

`P_pilot3ep_seed42` (variant, never in the main tables): `P_rgmfa.yaml`, seed 42, `train.epochs=3`, full train split,
2 workers. 0.23 GPU-hours. Training is otherwise healthy: val selection 0.855 / 0.912 / 0.929 after epochs 1–3.

| Epoch | gate L2 / L3 / L4 | gate entropy (max ln 3 = 1.10) | agreement L2 / L3 / L4 | agreement SD |
| --- | --- | --- | --- | --- |
| 1 | 0.000 / 0.000 / 0.9999 | 0.0008 | 0.011 / 0.012 / 0.027 | 0.085 |
| 2 | 0.000 / 0.000 / 1.000 | 0.0004 | 0.001 / 0.030 / 0.028 | 0.087 |
| 3 | 0.000 / 0.000 / 1.000 | 0.0003 | −0.009 / 0.021 / 0.015 | 0.089 |

Per condition (`scripts/evaluate.py` on the pilot's `best.pt`, epoch 3, per-image gates from `predictions_val.npz`):
the gate puts > 0.9 on layer4 for **100 % of images in every condition**, the mean gate is [0, 0, 1] for clean and for
every seen condition, and the clean-to-corrupted shift is 0. Agreement stays between −0.014 and 0.034 per scale in
every condition, with the same SD (0.087–0.091) clean and corrupted.

**Consequence.** As implemented, P is a layer4-only model: the gate is not input-conditioned in practice and the
agreement cue is unused. A2 has the same gate (without the 3 agreement inputs) and should collapse the same way, so
A1 vs A2 vs P would compare a uniform mix with two layer4-only models, and A2 vs P could not test agreement
(protocol §5, agreement check). The Phase 2 smoke run (10 % data, 1 epoch) showed the same; this confirms it on full data.

**Mechanism.** `z = Σ g_i h_i`, `g = softmax(MLP([h2; h3; h4 (; a)]))`, trained at the head learning rate (5e-4, 5× the
backbone). The ImageNet layer4 features separate the classes far better than layer2/3 at the start, so the gradient
pushes the gate toward layer4. Once the softmax saturates, the gradients that reach the layer2/3 projections are
multiplied by gate weights ≈ 0, so those branches stop learning and never become competitive: the collapse is
self-reinforcing (the usual mixture-of-experts gate collapse). The agreement inputs are cosines between projections
that never learned a shared space, so they stay ≈ 0 and carry no signal.

**Options for TV1** (a method decision; protocol §4: any change goes to A2 and P alike, with the same budget):
1. **Balance loss on the batch-mean gate** (MoE-style importance/load-balancing term, e.g. KL(mean_batch g ‖ uniform)):
   keeps all scales in use on average while still allowing per-image choices. The standard fix for gate collapse.
2. **Gate warm-up:** uniform mixing (as A1) for the first 1–2 epochs, then the learned gate, so all projections learn first.
3. **Gate floor:** g' = (1 − ε) g + ε/3 (e.g. ε = 0.2): every branch always gets some gradient. Prevents total
   collapse but the gate can still sit at the floor.
4. **Per-scale auxiliary losses with a shared classifier** (deep supervision): each h_i is trained to classify on its own,
   in the same class space. This fixes the root cause (h2/h3 never learn) and also makes the cosine agreement meaningful,
   because the scales then share one embedding space. It changes the training objective, so it would apply to A1/A2/P alike.
5. Lower gate learning rate, a temperature on the scores, or zero-initialising the last gate layer only slow the
   saturation; the gate is already near-uniform at initialisation and still collapses within one epoch.

Each option can be checked with the same 3-epoch pilot (≈ 15 min): gate entropy, the share of images with max gate > 0.9,
and whether the gate shifts between clean and corrupted conditions (the per-condition means of the
`gates` and `agreement` arrays that `scripts/evaluate.py` saves in `predictions_val.npz`).

## B1 and B2 (seed 42)

`run_matrix.py --configs B1 B2 --seeds 42 --set data.num_workers=2` (train, then val evaluation), suite v2, `train_seen.yaml` v3,
25 epochs, batch 32, AMP, RTX 2050. B1 trained at `4b84401` and B2 at `94438bc`, which adds only this note and the P pilot's
run files to `4b84401` (no code change). Both were evaluated at `94438bc` with a clean tree (`code_dirty: false`).

**Training health:** no gradient, loss, checkpoint or VRAM problems.
- No NaN, warnings or restarts in either log.
- Peak GPU memory 0.93 GiB of 4 GiB; about 355 train img/s; 262 s per epoch.
- GPU-hours: B1 1.81, B2 1.83.
- Both checkpoints load and score in `scripts/evaluate.py` (`checkpoint_inference: true`).
- B2's logged loss is CE + 4.0 × JS (0.0132 + 4 × 0.0026 = 0.0236 at the last epoch). B1 logs the JS term without training on it.
- The best epoch is the last one (25 of 25) for both; `best_epoch` in `meta.json` counts from 0, so it reads 24.
  Selection was still rising slowly as the cosine schedule reached zero.

Val results (`runs/<run>/eval_val.json`; seed 42; B0 is the suite-v2 re-score):

| Run | Clean acc | Clean macro-F1 | Seen acc (9 conditions) | Selection |
| --- | --- | --- | --- | --- |
| B0 | 96.16 | 96.07 | 74.76 | 85.46 |
| B1 | 96.36 | 96.28 | 94.92 | 95.64 |
| B2 (λ = 4) | 96.01 | 95.93 | 94.93 | 95.47 |

Per condition (accuracy %, L1 / L2 / L3):

| Run | Gaussian noise | Gaussian blur | JPEG |
| --- | --- | --- | --- |
| B0 | 91.95 / 74.44 / 55.50 | 91.68 / 77.43 / 57.18 | 90.88 / 76.19 / 57.59 |
| B1 | 96.22 / 96.12 / 95.71 | 95.84 / 95.22 / 93.54 | 95.51 / 94.57 / 91.57 |
| B2 | 95.92 / 95.78 / 95.65 | 95.58 / 95.16 / 93.73 | 95.46 / 94.58 / 92.53 |

**Findings** (one seed, so none of them is a result yet):
1. **Training on seen corruptions closes most of the gap on seen conditions.**
   - B1 is 20.2 pp above B0 on seen conditions and 0.2 pp above it on clean images.
   - B1's seen accuracy is only 1.4 pp below its clean accuracy, against 21.4 pp for B0.
2. **B2 at λ = 4 does not beat B1 on val at seed 42.**
   - On seen conditions they are tied (paired over the 56,664 seen predictions: B2 is right where B1 is wrong 746 times,
     and the reverse 740 times).
   - On clean images B2 is 0.35 pp lower (57 vs 79 discordant images).
   - The one visible gain is JPEG L3: +0.96 pp (161 vs 100).
   - The JS term does what it is meant to: the clean-to-corrupted divergence at the last epoch is 0.0026 for B2 against
     0.0046 for B1. It just doesn't change accuracy here.
3. **Consequence for Phase 4.**
   - Seen val is close to its ceiling for every model trained on seen corruptions, so differences between B1, B2, the λ
     grid and P on the selection score will be small, possibly within seed noise.
   - The λ grid (1, 12) should be read with that in mind: a tie on selection is a likely outcome.
   - Seen val cannot show the main hypothesis (P vs B2 on unseen families). It only appears on the test split after the
     freeze (protocol).
4. **Training-time val and `evaluate.py` differ by at most 2 predictions.** For B2 the seen predictions differ in 2 of
   56,664; for the P pilot the clean predictions differ in 1 of 6,296. This is GPU numeric nondeterminism on near-ties;
   it did not change the selected epoch. The reported numbers are always the evaluator's (`eval_val.json`).

Checkpoints and paired predictions (not in git; uploaded to `DL-261/rgmfa-runs` on 30/11, hashes checked there):

| Run | `best.pt` sha256 | `predictions_val.npz` sha256 |
| --- | --- | --- |
| B1_seed42 | `fad34da9ba1e423f50e16dd2458eb85293e1f4b509693347b4187b4b01d9f63c` | `e2731aa47feba3c65760c40986fe087378b5b848df847b157af4282ba9e74c8e` |
| B2_seed42 | `2df6d425168748865b9b152e4bbd6389b385f2d038dc22236bf0ef53347b006e` | `6429e75df6160399d840bb8356c18ebc27711c8432f23477a37019aa46b62307` |

## P (seed 42, full run)

`run_matrix.py --configs P --seeds 42 --set data.num_workers=2`: λ 4, gate balance weight β 0.25 (decisions.md 2026-11-30),
25 epochs, batch 32, AMP, RTX 2050. Trained and evaluated at `f4b8816` with a clean tree (`git_dirty` and `code_dirty`
false).

**Training health:** no NaN, warnings or restarts.
- Peak GPU memory 0.95 GiB; about 316 train img/s; 283 s per epoch; 1.97 GPU-hours.
- The logged loss at the last epoch is CE + 4 × JS + 0.25 × balance = 0.0146 + 4 × 0.0027 + 0.25 × 0.0076 = 0.0272.
  The balance term ends at about 13 % of the CE term, so it does not dominate late in training.
- The best epoch is the last one (25 of 25), as for B1 and B2.

**The gate stays healthy for all 25 epochs** (`scripts/gate_health.py --run runs/P_seed42`, val):

| | P pilot, 3 epochs | P, 25 epochs |
| --- | --- | --- |
| Mean gate l2 / l3 / l4 | 0.16 / 0.22 / 0.62 | 0.30 / 0.33 / 0.38 |
| gate_mi (input conditioning; 0 = same gate for every image) | 0.11 | 0.22 |
| Images with max gate > 0.9 | 0.1 % | 5.1 % |
| Mean clean-to-corrupted shift (max condition) | 0.036 (0.067) | 0.032 (0.068) |

- The batch-mean gate moved towards uniform, but per image the gate became *more* input-dependent (gate_mi doubled), so it
  did not drift into a flat, unconditioned gate.
- Under corruption the gate moves weight to layer4, more at higher severity: +0.014 / +0.047 / +0.055 at noise L3 /
  blur L3 / JPEG L3.
- Agreement (leave-one-out): l3 ≈ 0.25 and l4 ≈ 0.30 are clearly away from 0; l2 stays near 0 (−0.03 clean,
  −0.06 at JPEG L3). Differences between conditions are small (protocol §5 check: passes for l3/l4, weak).

Val results (`eval_val.json`):

| Run | Clean acc | Seen acc | Selection | Noise L1 / L2 / L3 | Blur L1 / L2 / L3 | JPEG L1 / L2 / L3 |
| --- | --- | --- | --- | --- | --- | --- |
| B2 (λ = 4) | 96.01 | 94.93 | 95.47 | 95.92 / 95.78 / 95.65 | 95.58 / 95.16 / 93.73 | 95.46 / 94.58 / 92.53 |
| P | 95.97 | 95.05 | 95.51 | 95.82 / 96.00 / 95.70 | 95.71 / 95.71 / 94.04 | 95.39 / 94.66 / 92.39 |

- **P ties B2 on val at seed 42.** Pooled over the 56,664 seen predictions, P is right where B2 is wrong 962 times and the
  reverse 896 times. Per condition the difference is −0.14 to +0.56 pp. The largest is blur L2 (120 vs 85, exact McNemar
  p = 0.017 uncorrected), which is not significant after correcting for 10 conditions.
- As expected from finding 3 above, seen val cannot separate the models. H1 (P vs B2 on unseen families) needs the test
  split after the freeze.

| Run | `best.pt` sha256 | `predictions_val.npz` sha256 |
| --- | --- | --- |
| P_seed42 | `8b0dec4b79ffd193f86d46f41582a3bb256a87641717c43bae32feeba6d227cd` | `b82c802aa4a7788a4dd5bea5d953482ac33fd5117fe4a5a6ad908edc489d256b` |

Both are in `DL-261/rgmfa-runs` (uploaded 30/11, hashes checked there).

## Next

- Phase 3 acceptance: B0, B1, B2 and P have val results.
- Training moves to molab (`scripts/molab/README.md`; 96 GB Blackwell GPU). **Every run compared in the paper is
  trained there** (decisions.md 2026-11-30); the laptop runs above stay as pilots.
- First molab job, seed 42, stored under `molab/` in `DL-261/rgmfa-runs`: the λ grid on B2 (λ = 4, 1, 12), then B0 and
  B1, which do not depend on λ. The molab λ = 4 run against this laptop's B2_seed42 shows how much the platform alone
  moves the numbers.
- Then A1, A2 and P with the chosen λ, and seeds 123 and 2026. If λ ≠ 4, P seed 42 is trained again at that λ anyway.
- To settle when the first molab runs return: how they replace the laptop pilots under `runs/<run>/` and in
  `experiments/index.csv` (the run IDs are the same).
- Phase 4 (plan): A0/A1/A2 ablation runs, seeds 123 and 2026, freeze.
