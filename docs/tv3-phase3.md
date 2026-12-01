# TV3 Phase 3: pilot runs B1, B2 and P (seed 42)

- **Date:** 30 November 2026. **Owner:** TV3. **Branch:** `tv3/phase3-pilots` (from master `4b84401`).
- **Plan, phase 3 (Giai đoạn 3), TV3:** train B1, B2 and P with one seed and fix gradient, loss, checkpoint and VRAM
  problems. Deliverables: pilot checkpoints and training logs. Phase 3 acceptance: validation results for B0, B1, B2
  and P; A1 and A2 ready for ablation (TV1).
- All runs use the code of master `4b84401` (B2 trained at `94438bc`, which adds no code), with clean trees, suite v2 and
  `train_seen.yaml` v3. Their `meta.json` records both config hashes.
- **01/12: these laptop runs are pilots now.** Every run compared in the paper is trained on molab (decisions.md
  2026-11-30), so their folders were renamed `runs/<Model>_laptop_seed42/` (B0, B1, B2, P); the names below are the
  old ones. Their checkpoints stay at the top level of `DL-261/rgmfa-runs`. See "molab job 01" at the end.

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

## molab job 01 (seed 42): the λ grid, B0 and B1

Notebook `scripts/molab/README.md`, 30/11. Every check in cell 4 passed:
- the install kept molab's torch 2.11.0+cu130, with Pillow, OpenCV and numpy as locked;
- every image matched the committed manifest;
- the suite v2 fingerprint equals the laptops' `43fa43b7…cdcd332`;
- the test suite passed;
- ResNet-18 under AMP ran at 4,694 img/s on the model alone (laptop 396).

B2 λ = 1 and λ = 12 were trained at `b324491`; B2 λ = 4, B0 and B1 at `ac61c3d`. Between the two commits only
`run_matrix.py`, `check_env.py`, tests and READMEs changed. All five runs used clean trees and are stored under
`molab/<run>/` in `DL-261/rgmfa-runs`. The first attempt trained only λ = 1 and λ = 12: the clone's `runs/` held the
laptop runs' committed files, and `train.py` refuses a folder that already holds a run. PR #17 fixed it: molab now
trains into `/tmp/rgmfa-runs`, and a failed run no longer stops the matrix.

**Speed.** One epoch takes 43 s for B0 and 67–70 s for the two-view models, including the per-epoch validation on
62,960 images. One run takes 0.31 GPU-hours (B0) or 0.46–0.48 (two-view); the laptop needed 1.8–2.0. Data loading now
limits training, not the GPU.

**Val results** (fp32 `evaluate.py` on `best.pt`):

| Run | Clean | Seen | Selection | Best epoch |
|---|---|---|---|---|
| B0_seed42 | 95.73 | 75.53 | 85.63 | 16 |
| B1_seed42 | 95.98 | 94.85 | 95.42 | 25 |
| B2_lam1_seed42 | 96.22 | 95.04 | **95.63** | 22 |
| B2_lam4_seed42 | 95.76 | 94.91 | 95.33 | 23 |
| B2_lam12_seed42 | 95.41 | 94.57 | 94.99 | 25 |

**λ = 1 is chosen** (protocol §4, decisions.md 2026-12-01). The paired counts below give the images the first run gets
right and the second gets wrong, then the reverse, with an exact McNemar test. The seen counts pool 9 conditions over
the same 6,296 images, so their p-values are optimistic.

| Pair | Clean | Seen |
|---|---|---|
| λ = 1 vs λ = 4 | 77 / 48, p 0.012 | 770 / 696, p 0.057 |
| λ = 4 vs λ = 12 | 86 / 64, p 0.086 | 892 / 697, p 1e-6 |
| λ = 1 vs λ = 12 | 122 / 71, p 0.0003 | 1064 / 795, p 5e-10 |
| B2 λ = 1 vs B1 | 59 / 44, p 0.17 | 670 / 562, p 0.002 |
| B2 λ = 4 vs B1 | 60 / 74, p 0.26 | 810 / 776, p 0.41 |

- λ = 1 beats λ = 4 by 0.30 pp: under the 0.5 pp noise floor of §5, but §4 takes the best value.
- The consistency term helps a little at λ = 1 and not at λ = 4. λ = 12 costs clean accuracy (−0.81 pp against λ = 1)
  and is ahead only at the hardest levels (blur L3 93.76 vs 93.55, JPEG L3 92.77 vs 92.26).

**Platform.** molab against laptop, same config and seed:

| Run | Laptop | molab | Δ selection | Clean, molab / laptop right | Seen, molab / laptop right | Same predictions |
|---|---|---|---|---|---|---|
| B2 λ = 4 | 95.47 | 95.33 | −0.14 | 66 / 82, p 0.22 | 852 / 864, p 0.79 | 96.6 % |
| B1 | 95.64 | 95.42 | −0.23 | 57 / 81, p 0.05 | 838 / 878, p 0.35 | 96.6 % |

Seen accuracy is the same on both machines. Clean accuracy is 0.25–0.4 pp lower on molab for B0, B1 and B2. With one
run per machine this cannot be told apart from the spread between seeds. It is not noise within a machine: job 02b
retrained `B2_lam1_seed42` and got the same weights bit for bit (next section). The gap comes from the machines: with 2
or 16 DataLoader workers the training augmentations are drawn from different worker seeds, and the GPUs and torch builds
round differently.
B0 is not a platform check: the laptop B0 checkpoint was selected under suite v1 (epoch 25), the molab one under v2
(epoch 16). B0's seen accuracy swings by several pp between epochs, because it never trains on corruption.

| Run | `best.pt` sha256 | `predictions_val.npz` sha256 |
|---|---|---|
| B0_seed42 | `12dcb09e5b825831646d4e27392870bcea5ee2f98d56accba77e3cfa00d5dfd4` | `74abf2118bca041385ac2093c77c3f84ae043a9b0618ca772fa8b6125dc92373` |
| B1_seed42 | `a10ed51525defee6cfc963d8833006b332facb0cae842c208aade6d4506671e6` | `82dc6880f2d7d489bdbd11ba5b14ca7bdf89405e2e5a9ac93fa2c4552d21f581` |
| B2_lam1_seed42 | `fa171c70722801c410c5506265a5b27a86dcfd8cd968d6be26b41896fbebe493` | `94784b7b550194fc7a1e8c9b61d08d31c457911de978cb08ebad5fca26b7d4d0` |
| B2_lam4_seed42 | `f143179cc71d699f2e9e089f9a2ca7211e8bb57fa59b26b69093ed497ec12771` | `f57beb673fa6c01b569635a50e3bffbcc9378d55883b20c3ec5cdd065e90cfba` |
| B2_lam12_seed42 | `e3d6206420874970b360eb8a9fba31d8874870f42200166831d9eccf0ddf69ae` | `ffca3587cf29945b4618f80ed8c3eef6edd0240b53b2a9370ad6dcdeb9bfc7ec` |

`B2_lam4_seed42` was trained as `B2_seed42` while λ = 4 was the config default. It was renamed in the repo and in
`DL-261/rgmfa-runs` on 01/12, so its files still say `B2_seed42`.

## molab jobs 02 and 02b (seed 42): A1, A2 and P

**Job 02 trained the old code.** Its `git pull` (cell 2) failed. Job 01's first attempt had left `B2_lam1_seed42/` and
`B2_lam12_seed42/` files in the clone's `runs/`, and the λ commit (`8a17f72`) tracks the same paths. Cell 5 did not
check the pull, so the job ran at `ac61c3d`, where the configs still had λ = 4:
- A1, A2 and P trained at λ = 4. They are kept as variants `A1_lam4_seed42`, `A2_lam4_seed42` and `P_lam4_seed42`
  (renamed in `DL-261/rgmfa-runs` on 01/12, commit `832918a208`; the files inside still say `<Model>_seed42`).
- `run_matrix.py` found job 01's λ = 4 run in `/tmp/rgmfa-runs/B2_seed42`, skipped it as finished and stored it again as
  `molab/B2_seed42`, byte-identical to `molab/B2_lam4_seed42`. That copy was deleted.

PR #19 (`1dcaca1`) fixed both. Cell 2 sets the clone to `origin/master`, and cell 5 starts only there and trains into a
folder per job. `run_matrix.py` now skips a run, local or stored, only when its `config.yaml` matches the config it
would train; otherwise the run fails with the settings that differ.

**Job 02b** trained B2, A1, A2 and P at λ = 1 at `1dcaca1` (clean tree), 0.47–0.48 GPU-hours per run.

**Reproducibility.** The new `B2_seed42` and job 01's `B2_lam1_seed42` share config, seed, machine and 16 workers.
They were trained at `b324491` and `1dcaca1`, which do not differ in B2's training code. Their weights are
bit-identical (122 tensors), and so are the training columns of `log.csv` and all 62,960 val predictions. `best.pt`
differs only in the run name, the commit and the timing it records. So training on molab is deterministic for a given
seed and worker count, although `cudnn.benchmark` is off and no deterministic mode is set. Different runs differ only
through the seed, and against the laptop also through the machine.

**Val results** (fp32 `evaluate.py` on `best.pt`). Worst seen is the lowest of the nine seen conditions; for every run
it is JPEG L3.

| Run | Clean | Seen | Selection | Worst seen | Best epoch |
|---|---|---|---|---|---|
| B1_seed42 | 95.98 | 94.85 | 95.42 | 91.99 | 25 |
| B2_seed42 | 96.22 | 95.04 | **95.63** | 92.26 | 22 |
| A1_seed42 | 95.93 | 94.53 | 95.23 | 91.12 | 25 |
| A2_seed42 | 95.95 | 94.70 | 95.33 | 91.79 | 25 |
| P_seed42 | 95.87 | 94.78 | 95.33 | 92.03 | 25 |
| B2_lam4_seed42 | 95.76 | 94.91 | 95.33 | 92.69 | 23 |
| A1_lam4_seed42 | 95.70 | 94.67 | 95.18 | 91.96 | 23 |
| A2_lam4_seed42 | 95.68 | 94.60 | 95.14 | 92.52 | 24 |
| P_lam4_seed42 | 95.81 | 94.86 | 95.34 | 92.46 | 25 |

A2 and P have exactly the same selection score at λ = 1: P gets 5 fewer clean images right and 45 more seen ones.

**Paired counts**, as for job 01: images the first run gets right and the second gets wrong, then the reverse, with an
exact McNemar test. The seen counts pool 9 conditions over the same images, so their p-values are optimistic.

| Pair | Clean | Seen | Δ selection | Same predictions |
|---|---|---|---|---|
| B2 vs B1 | 59 / 44, p 0.17 | 670 / 562, p 0.002 | +0.21 | 97.5 % |
| A1 vs B2 | 81 / 99, p 0.20 | 834 / 1126, p 5e-11 | −0.40 | 96.1 % |
| A2 vs A1 | 79 / 78, p 1.00 | 1010 / 911, p 0.025 | +0.10 | 96.2 % |
| P vs A2 | 65 / 70, p 0.73 | 905 / 860, p 0.29 | 0.00 | 96.5 % |
| P vs B2 | 69 / 91, p 0.097 | 837 / 985, p 0.0006 | −0.31 | 96.3 % |
| P vs A1 | 75 / 79, p 0.81 | 1032 / 888, p 0.001 | +0.10 | 96.2 % |
| A1 vs B2, λ = 4 | 77 / 81, p 0.81 | 906 / 1043, p 0.002 | −0.15 | 96.1 % |
| A2 vs A1, λ = 4 | 76 / 77, p 1.00 | 950 / 987, p 0.41 | −0.04 | 96.2 % |
| P vs A2, λ = 4 | 78 / 70, p 0.57 | 959 / 811, p 0.0005 | +0.19 | 96.5 % |
| P vs B2, λ = 4 | 82 / 79, p 0.87 | 914 / 940, p 0.56 | 0.00 | 96.4 % |

- **B2 leads at seed 42.** P is 0.31 pp behind it at λ = 1 and level with it at λ = 4. The experiment plan's ablation
  review says to document such a negative finding and check the data and losses on validation. That is for the team
  to decide; nothing is recorded in `decisions.md` yet.
- Every gap between models at one seed is under the 0.5 pp noise floor of §5. McNemar counts only the chance in which
  images are drawn, not the spread between seeds. Job 03 adds seeds 123 and 2026.
- The projected multi-scale head loses on seen corruptions (A1 vs B2), learned weights win part of it back (A2 vs A1),
  and P vs A2 is level at λ = 1 and +0.19 pp at λ = 4. By the agreement check of protocol §5, neither says much about
  the agreement cue itself: P's agreement values change by at most 0.017 between conditions at λ = 4, and by at most
  0.033 at λ = 1 (job 03). A0, with A1's projection head on layer4 only, separates the head from the multi-scale fusion
  (job 03).
- λ was chosen on B2 alone (§4). Going from 4 to 1 raised B2's selection by 0.30 pp, A1's by 0.05, A2's by 0.18 and
  P's by −0.01. At λ = 4, P only ties B2, so the conclusion does not depend on λ, but the paper's limitations should
  say that λ was tuned on the baseline.

**Gate health** (`scripts/gate_health.py`, val; shift = half the L1 distance between an image's corrupted and clean gate):

| Run | Mean gate l2 / l3 / l4 | gate_mi | Entropy | Max weight > 0.9 | Shift at JPEG L3 |
|---|---|---|---|---|---|
| A2_seed42 (λ = 1) | .308 / .325 / .367 | 0.231 | 0.865 | 9.9 % | 0.057 |
| P_seed42 (λ = 1) | .305 / .329 / .366 | 0.251 | 0.845 | 9.0 % | 0.057 |
| A2_lam4_seed42 | .296 / .322 / .381 | 0.213 | 0.880 | 6.9 % | 0.073 |
| P_lam4_seed42 | .297 / .322 / .381 | 0.247 | 0.846 | 7.4 % | 0.072 |
| P laptop pilot (λ = 4) | .295 / .327 / .378 | 0.224 | 0.869 | 5.1 % | 0.068 |

Neither gate collapses as in the 3-epoch pilot. Under corruption both move weight to layer4, by about 0.03 at JPEG L3
at λ = 1 and 0.06 at λ = 4. β = 0.25, chosen at λ = 4, holds at λ = 1.

**Platform, third check.** P at λ = 4, molab against the laptop pilot: selection −0.17 pp, clean 75 / 85 (p 0.48), seen
888 / 992 (p 0.018), 96.3 % of predictions the same. As for B1 and B2, the molab run is slightly lower.

| Run | `best.pt` sha256 | `predictions_val.npz` sha256 |
|---|---|---|
| B2_seed42 | `106e75d4448144c6e84f8282498f9cd10ab5fb5c69ff2e2665b10b4dfbd6d62c` | `94784b7b550194fc7a1e8c9b61d08d31c457911de978cb08ebad5fca26b7d4d0` |
| A1_seed42 | `15466d27c32eeade6a453180b1d38e1e4026e221115a9df4feea4ff4667b7a0b` | `6b13ab7c47e7eae8327725d6027c7512879d36e19fe414e8a90d9460c46d36a7` |
| A2_seed42 | `4be0be896b114481b425b36daa4af989807c76a6ab57b94dc673641a3140519d` | `614894fe14563daaec9bb1bcb64d324df52f33a61d7cd20a05af409bd47d5ab4` |
| P_seed42 | `5a636e28d38e2a4563c844f1a262e2b2f46828cfeb6d9e9cc744b0efeceac555` | `88c740d557268e960975b10a44c323eb0ac60d697b47be5b7b29d7d5c97f69a9` |
| A1_lam4_seed42 | `6548147865a9da666ab1c745117553eca5b5045dbd1639d22e1c2e7944297836` | `57b6c430a8348b0daad4b3387cc30eb00e15ecd5ee6d3cf3b09da76883540bd1` |
| A2_lam4_seed42 | `f12f7cd6578af236cf77406a49b4e4bc8f2d11174b432d52e74133f0772bbbde` | `e8236f7dac3c80ad1ddf779bcda55b456c9fe3dd7737e3d7aba41fae1a7aa0c7` |
| P_lam4_seed42 | `71a5972060bae64eee067e82dc906b02272938082b71de8c650f4a6c006f93fb` | `016e03d44eebe361b2a8269386689ae8fd6803a166b3f23cff0fbda58a7850ac` |

## molab job 03: seeds 123 and 2026 for B2, A2 and P, and A0

**Run.** Job 03 trained at `d0031ae` (master after PR #20), clean tree, λ = 1, 0.45–0.48 GPU-hours per run. It stopped
after storing `B2_seed123`, `B2_seed2026` and `A2_seed123` (00:52–01:51 UTC on 01/12). Cell 5 ran again in a new
session at 02:20 UTC: `run_matrix.py` found the three stored configs equal to the current ones, skipped those runs and
trained `A2_seed2026`, `P_seed123`, `P_seed2026` and `A0_seed42`. For every run, `config.yaml` equals master's config
apart from the machine keys, and the hashes below match `DL-261/rgmfa-runs`.

**Val results** (fp32 `evaluate.py` on `best.pt`). Worst seen is JPEG L3 for every run.

| Run | Clean | Seen | Selection | Worst seen | Best epoch |
|---|---|---|---|---|---|
| B2_seed123 | 95.97 | 94.84 | 95.40 | 92.17 | 25 |
| B2_seed2026 | 95.89 | 94.79 | 95.34 | 91.87 | 25 |
| A2_seed123 | 96.16 | 94.79 | 95.47 | 91.74 | 24 |
| A2_seed2026 | 95.87 | 94.62 | 95.24 | 91.31 | 24 |
| P_seed123 | 95.98 | 94.71 | 95.35 | 92.22 | 23 |
| P_seed2026 | 96.05 | 94.77 | 95.41 | 92.06 | 25 |
| A0_seed42 | 96.01 | 94.72 | 95.37 | 91.77 | 23 |

**Three seeds** (mean ± sample SD over seeds 42, 123 and 2026). `aggregate_results.py` gives the same clean, seen and
selection numbers in `main_results.csv`, and the same deltas in `ablation.csv`.

| Model | Selection | Clean | Seen | Worst seen | Selection at 42 / 123 / 2026 |
|---|---|---|---|---|---|
| B2 | 95.46 ± 0.15 | 96.02 ± 0.17 | 94.89 ± 0.13 | 92.10 ± 0.21 | 95.63 / 95.40 / 95.34 |
| A2 | 95.35 ± 0.12 | 95.99 ± 0.15 | 94.70 ± 0.09 | 91.61 ± 0.26 | 95.33 / 95.47 / 95.24 |
| P | 95.36 ± 0.04 | 95.97 ± 0.09 | 94.76 ± 0.04 | 92.10 ± 0.10 | 95.33 / 95.35 / 95.41 |

**Paired counts per seed**, as before: images the first run gets right and the second gets wrong, then the reverse,
with an exact McNemar test. "All three" adds up the counts of the three seeds, and its Δ is the mean of the per-seed Δ
with their SD. The seen counts pool 9 conditions, and "all three" also pools seeds, over the same images, so those
p-values are optimistic.

| Pair | Seed | Clean | Seen | Δ selection | Same predictions |
|---|---|---|---|---|---|
| P vs B2 | 42 | 69 / 91, p 0.10 | 837 / 985, p 0.0006 | −0.31 | 96.3 % |
| P vs B2 | 123 | 77 / 76, p 1.00 | 877 / 949, p 0.10 | −0.06 | 96.4 % |
| P vs B2 | 2026 | 88 / 78, p 0.48 | 931 / 940, p 0.85 | +0.07 | 96.3 % |
| P vs B2 | all three | 234 / 245, p 0.65 | 2645 / 2874, p 0.002 | −0.10 (SD 0.19) | |
| P vs A2 | 42 | 65 / 70, p 0.73 | 905 / 860, p 0.29 | 0.00 | 96.5 % |
| P vs A2 | 123 | 66 / 77, p 0.40 | 861 / 907, p 0.28 | −0.13 | 96.4 % |
| P vs A2 | 2026 | 86 / 75, p 0.43 | 992 / 902, p 0.04 | +0.17 | 96.3 % |
| P vs A2 | all three | 217 / 222, p 0.85 | 2758 / 2669, p 0.23 | +0.01 (SD 0.15) | |
| A2 vs B2 | 42 | 71 / 88, p 0.20 | 838 / 1031, p 9e-6 | −0.31 | 96.3 % |
| A2 vs B2 | 123 | 74 / 62, p 0.35 | 879 / 905, p 0.55 | +0.07 | 96.5 % |
| A2 vs B2 | 2026 | 76 / 77, p 1.00 | 887 / 986, p 0.02 | −0.10 | 96.3 % |
| A2 vs B2 | all three | 221 / 227, p 0.81 | 2604 / 2922, p 2e-5 | −0.11 (SD 0.19) | |

**A0 at seed 42** (A1's projection head on layer4 only):

| Pair (seed 42) | Clean | Seen | Δ selection | Same predictions |
|---|---|---|---|---|
| A0 vs B2 | 67 / 80, p 0.32 | 803 / 984, p 2e-5 | −0.26 | 96.5 % |
| A1 vs A0 | 77 / 82, p 0.75 | 958 / 1069, p 0.01 | −0.14 | 96.1 % |
| A0 vs B1 | 75 / 73, p 0.93 | 896 / 969, p 0.10 | −0.05 | 96.4 % |
| A2 vs A0 | 75 / 79, p 0.81 | 933 / 945, p 0.80 | −0.04 | 96.4 % |
| P vs A0 | 75 / 84, p 0.53 | 928 / 895, p 0.45 | −0.04 | 96.3 % |

- **B2 leads on three seeds.** P is 0.10 pp behind it on average (−0.31, −0.06 and +0.07 at the three seeds), and A2
  0.11 pp. The gaps are under the 0.5 pp noise floor of §5 and no larger than the spread between seeds. So the main
  hypothesis, that P beats B2, is not supported on validation. The experiment plan's ablation review says to document
  this as a negative finding; that review and the design freeze are for the team, and nothing is recorded in
  `decisions.md`.
- **P and A2 are level, and that says little about agreement.** P is 0.01 pp ahead of A2 on average, with per-seed
  differences of either sign. The agreement check of protocol §5 (proposed) reads A2 vs P as a test of the agreement
  cue only if P's agreement values have moved away from 0 after training and differ between conditions. They moved,
  but hardly differ between conditions (gate health below), so A2 vs P is uninformative about agreement, not evidence
  against it. P varies least between seeds (SD 0.04, against 0.15 for B2) and ties B2 on the worst condition (92.10),
  where A2 is 0.49 pp lower. With three seeds that is a hint, not a finding.
- **A0 locates the loss at seed 42.** Of A1's 0.40 pp gap to B2, 0.26 pp comes with the projection head itself (A0 vs
  B2, seen p 2e-5) and 0.14 pp with uniform multi-scale fusion (A1 vs A0). A learned gate, with or without the
  agreement inputs, brings A2 and P back to A0 (−0.04 each), not above it. A0 has one seed. Three seeds (job 04)
  confirm only the cost of the head.

**Gate health** (`scripts/gate_health.py`, val; shift = half the L1 distance between an image's corrupted and clean gate):

| Run | Mean gate l2 / l3 / l4 | gate_mi | Entropy | Max weight > 0.9 | Shift at JPEG L3 |
|---|---|---|---|---|---|
| A2_seed42 | .308 / .325 / .367 | 0.231 | 0.865 | 9.9 % | 0.057 |
| A2_seed123 | .302 / .330 / .368 | 0.254 | 0.842 | 11.0 % | 0.056 |
| A2_seed2026 | .307 / .324 / .369 | 0.210 | 0.885 | 7.1 % | 0.054 |
| P_seed42 | .305 / .329 / .366 | 0.251 | 0.845 | 9.0 % | 0.057 |
| P_seed123 | .304 / .325 / .372 | 0.193 | 0.902 | 4.2 % | 0.053 |
| P_seed2026 | .304 / .327 / .368 | 0.260 | 0.835 | 9.2 % | 0.057 |

All six gates are input-conditioned (gate_mi 0.19–0.26) and none collapses. Under corruption they all move weight to
layer4, by about the same amount with or without the agreement inputs. P's agreement values have moved away from
their start near 0: on clean images they are −0.025 to −0.107 (layer2), 0.215 to 0.254 (layer3) and 0.281 to 0.308
(layer4) over the three seeds. But they hardly respond to corruption: the mean per scale changes by at most 0.016,
0.033 and 0.011 (seeds 42, 123 and 2026) between clean and any seen condition.

| Run | `best.pt` sha256 | `predictions_val.npz` sha256 |
|---|---|---|
| B2_seed123 | `2fb1aca85dfd713672ef68d3f5a1fd802c6dd09ffff297b9f276770ceeb057ac` | `fb24d21383d182fc82737df1f0d1fe8f89d92dbd84392c774da8ef19afe86eeb` |
| B2_seed2026 | `48fbfd0161bcccb9c735abf900ad44b546264014bffd8dfb554d8ddf8de1ed57` | `424ea6f3b140125bd787680793df4a542728ffc89812ef21629bad131076dbf1` |
| A2_seed123 | `c220971cf3c736b41a126d99d34d0142033184adc36e1baa54ad654352a053b6` | `897e5354f656651b45798ee3969dd63638eb50d64b96235a762c8de86c7f0c53` |
| A2_seed2026 | `e20ab430548cc17065ee0c368566c42a0c90dfa54f257ad87d60e3687e9b4b84` | `753b9a2bac508a669a79c21c142e6be67be928d5eb911c87e504e4d3acf68807` |
| P_seed123 | `7aa397a2288d2fff5fc36f954484c80e05723acfed905577351aa4569b6420d0` | `c9eccf36eb6a0d0ff5a9e292734390f77a1bf29a6c3ba81cea5e66b345531b75` |
| P_seed2026 | `eff655bf230690b40589e3004b57355343d8eb4917479377f184ac97d8dfae08` | `e03371a64292b383382b8ee171380258187b4cfcc3c1a925d467ff0b5e5755d8` |
| A0_seed42 | `0d85cb0f219a1a6e83f4fa8fec704de0646007ad521c8f550d606558fdb2b751` | `d3c553c6244278344714dce56752ddd89015edaf4dba8956099ffa880451bac2` |

## molab job 04: seeds 123 and 2026 for B1, A1, A0 and B0

**Why.** After job 03, B2, A2 and P had three seeds, and B0, B1, A1 and A0 had one. The seed-42 steps between them
(B1 → B2 +0.21, B2 → A0 −0.26, A0 → A1 −0.14, A1 → A2 +0.10 pp) were no larger than the spread between seeds that job 03
measured (P vs B2 from −0.31 to +0.07), so they could not be read. Job 04 gives every model seeds 42, 123 and 2026, with
the same configs, nothing tuned and validation only. The experiment plan had given extra seeds to B2, A2 and P only;
these were added after job 03, and the registry marks them `seed_extension`.

**Run.** Trained and evaluated at `634ec53` (master after PR #21), clean tree, in 212 minutes for the eight runs
(0.46–0.47 GPU-hours each, 0.31 for B0). Each `config.yaml` equals master's config and the model's seed-42 config,
apart from the seed and the machine keys. The seed-42 runs were trained at `ac61c3d` (B0, B1), `1dcaca1` (A1) and
`d0031ae` (A0). From `ac61c3d` to `634ec53` only the λ lines of the other configs and a config-comparison helper that
training does not use changed; from `1dcaca1` and `d0031ae`, nothing in `rgmfa/`, `configs/` or `scripts/train.py`. The
hashes below match `DL-261/rgmfa-runs`.

**Val results** (fp32 `evaluate.py` on `best.pt`). Worst seen is the lowest of the nine seen conditions: JPEG L3 for
every run except `B0_seed42`, where it is blur L3 (54.45; JPEG L3 56.99).

| Run | Clean | Seen | Selection | Worst seen | Best epoch |
|---|---|---|---|---|---|
| B1_seed123 | 96.05 | 94.76 | 95.40 | 91.55 | 25 |
| B1_seed2026 | 96.06 | 94.82 | 95.44 | 91.60 | 23 |
| A1_seed123 | 96.05 | 94.81 | 95.43 | 91.50 | 23 |
| A1_seed2026 | 95.92 | 94.56 | 95.24 | 91.31 | 22 |
| A0_seed123 | 95.82 | 94.71 | 95.27 | 91.85 | 24 |
| A0_seed2026 | 95.70 | 94.70 | 95.20 | 91.96 | 25 |
| B0_seed123 | 95.90 | 75.87 | 85.89 | 51.70 | 25 |
| B0_seed2026 | 96.19 | 74.42 | 85.30 | 52.72 | 19 |

**All seven models, three seeds** (mean ± sample SD). `aggregate_results.py` gives the same clean, seen and selection
numbers in `main_results.csv`, and the same deltas in `ablation.csv`.

| Model | Selection | Clean | Seen | Worst seen | Selection at 42 / 123 / 2026 |
|---|---|---|---|---|---|
| B0 | 85.61 ± 0.29 | 95.94 ± 0.23 | 75.27 ± 0.76 | 52.95 ± 1.39 | 85.63 / 85.89 / 85.30 |
| B1 | 95.42 ± 0.02 | 96.03 ± 0.04 | 94.81 ± 0.05 | 91.71 ± 0.24 | 95.42 / 95.40 / 95.44 |
| B2 | 95.46 ± 0.15 | 96.02 ± 0.17 | 94.89 ± 0.13 | 92.10 ± 0.21 | 95.63 / 95.40 / 95.34 |
| A0 | 95.28 ± 0.09 | 95.84 ± 0.16 | 94.71 ± 0.01 | 91.86 ± 0.10 | 95.37 / 95.27 / 95.20 |
| A1 | 95.30 ± 0.11 | 95.97 ± 0.07 | 94.63 ± 0.15 | 91.31 ± 0.19 | 95.23 / 95.43 / 95.24 |
| A2 | 95.35 ± 0.12 | 95.99 ± 0.15 | 94.70 ± 0.09 | 91.61 ± 0.26 | 95.33 / 95.47 / 95.24 |
| P | 95.36 ± 0.04 | 95.97 ± 0.09 | 94.76 ± 0.04 | 92.10 ± 0.10 | 95.33 / 95.35 / 95.41 |

**Ablation steps**, matched seeds. Δ is the later model minus the earlier one. The counts are images the later model
gets right and the earlier one gets wrong, then the reverse, summed over the three seeds, with an exact McNemar test.
They pool conditions and seeds over the same images, so the p-values are optimistic.

| Step | Δ selection at 42 / 123 / 2026 | Mean ± SD | Clean, three seeds | Seen, three seeds |
|---|---|---|---|---|
| B0 → B1 (augmentation) | +9.79 / +9.52 / +10.14 | +9.81 ± 0.31 | 284 / 267, p 0.50 | 35338 / 2126, p < 1e-12 |
| B1 → B2 (consistency loss) | +0.21 / 0.00 / −0.10 | +0.04 ± 0.16 | 155 / 156, p 1.00 | 1925 / 1788, p 0.03 |
| B2 → A0 (projection head) | −0.26 / −0.14 / −0.14 | −0.18 ± 0.07 | 221 / 255, p 0.13 | 2588 / 2895, p 4e-5 |
| A0 → A1 (multi-scale) | −0.14 / +0.16 / +0.04 | +0.02 ± 0.15 | 253 / 230, p 0.32 | 2916 / 3052, p 0.08 |
| A1 → A2 (learned gate) | +0.10 / +0.05 / +0.01 | +0.05 ± 0.04 | 243 / 238, p 0.86 | 2933 / 2808, p 0.10 |
| A2 → P (agreement) | 0.00 / −0.13 / +0.17 | +0.01 ± 0.15 | 217 / 222, p 0.85 | 2758 / 2669, p 0.23 |
| B2 → P (full method) | −0.31 / −0.06 / +0.07 | −0.10 ± 0.19 | 234 / 245, p 0.65 | 2645 / 2874, p 0.002 |

- **Augmentation is the only large effect** (+9.81 ± 0.31 pp).
- **The consistency loss adds nothing measurable to the selection score:** +0.04 ± 0.16. Seed 42's +0.21 does not
  replicate. B1 is the most stable model across seeds (SD 0.02).
- **The projection head costs about 0.2 pp** (−0.18 ± 0.07), negative at all three seeds, but under the 0.5 pp noise
  floor of §5.
- **From A0 on, no step moves the selection score measurably:** multi-scale +0.02, learned gate +0.05, agreement
  +0.01 pp. The seed-42 readings in the sections on jobs 02/02b and 03 (uniform fusion costs 0.14 pp, the learned gate
  wins it back) were seed noise.
- **B2 still leads**, and P is 0.10 pp behind it: the 128-d head costs 0.18 pp and the steps after it add back 0.08.
  The ablation review and the design freeze are for the team; nothing is recorded in `decisions.md`.

**Worst seen condition (JPEG L3), exploratory.** The same steps at the hardest seen condition, a secondary endpoint.
Tests per condition are exploratory and not adjusted for multiplicity (experiment plan, "Final evidence").

| Step | Δ JPEG L3 at 42 / 123 / 2026 | Mean | Counts, three seeds |
|---|---|---|---|
| B0 → B1 | +35.01 / +39.85 / +38.88 | +37.91 | 7393 / 232, p < 1e-12 |
| B1 → B2 | +0.27 / +0.62 / +0.27 | +0.39 | 379 / 306, p 0.006 |
| B2 → A0 | −0.49 / −0.32 / +0.10 | −0.24 | 462 / 507, p 0.16 |
| A0 → A1 | −0.65 / −0.35 / −0.65 | −0.55 | 488 / 592, p 0.002 |
| A1 → A2 | +0.67 / +0.24 / 0.00 | +0.30 | 528 / 471, p 0.08 |
| A2 → P | +0.24 / +0.48 / +0.75 | +0.49 | 522 / 430, p 0.003 |
| B2 → P | −0.24 / +0.05 / +0.19 | 0.00 | 510 / 510, p 1.00 |

Besides augmentation, three steps have the same sign at all three seeds at JPEG L3: the consistency loss (+0.39 pp),
uniform multi-scale fusion (−0.55) and agreement (+0.49). The learned gate and agreement add back more than uniform
fusion loses (+0.79 against −0.55), and P ends level with B2. By the agreement check of §5, A2 vs P still does not test
the agreement cue itself, because P's agreement values hardly differ between conditions (job 03).

| Run | `best.pt` sha256 | `predictions_val.npz` sha256 |
|---|---|---|
| B1_seed123 | `4289867158e87af5d4322b0c520130b2fd929db27124330fe0acfc20f521c0dc` | `ade79965b3f05a6d1e1f892232bbb60aaf8ff599b9a557f88df9cd4e6c857ac3` |
| B1_seed2026 | `05bb2ac3ac983cad25bb17003adad83f0348c61ec58c9b507ace8f42d7577ab2` | `1dd354203a2acf779294b5c491f436fb0267fb3d1e249365a264082213232064` |
| A1_seed123 | `ed7c9f1e527228b3fcd778f00408c3efe7fe3c66162d96a90a5b9f8b4fc1f34e` | `5c6492466603e44743e5ac83b5936d76f29b2a73bc5e1732da084083ddb5fd8e` |
| A1_seed2026 | `16f580092177d718b7859c18b9672b9f6d3cbaa07f23a09d5965fdc8d83df883` | `40c5b1f06d4d0eeb6ddcd6427c3d4a561170651c80ded0af791a345469d8b199` |
| A0_seed123 | `48bf28a1402d358a891dd70c06ed493fc3f383e3b9a695d35dd81090d969d141` | `a0a837b4adbe192d173285e171edf2706bf32bbc280bffdd1f9e72aef4264dd4` |
| A0_seed2026 | `de243ff8835a51f72db1bb27f6b15c75a52797b6b4454530afa0a13c15b62e5a` | `0a75a8dc2b1f175508ffa7228e56f659e59cbdd8043b0d461a985aa1b885d280` |
| B0_seed123 | `2d6477d6bc1dad48eeae0d557bc71057f613ce4d62b35e237507356ee8ff1cb2` | `32b88b7f0444e95e7377d65118a91518040772b41bca9f0287e03d968491316f` |
| B0_seed2026 | `656b8ebd5aecf76e208e32cd18fd9191c0c0aaedf47c8ac7cb88ddfba3c2b8bb` | `f353a6f0d70eea70e2da33265163a664ed9dd5c37213a7fadd1f2a28343e231b` |

## Next

- The team's ablation review, now with seeds 42, 123 and 2026 for all seven models (experiment plan, "Pilot and
  ablation review"), and the design freeze, both recorded in `decisions.md` by the team.
- Optional before the freeze, if the team wants them: A1c and X at seed 42, one molab job.
- After the freeze: the single test evaluation (protocol §6).
