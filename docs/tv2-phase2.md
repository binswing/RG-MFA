# TV2 Phase 2: corruption suite v2 (severities, parameter table, seed checks)

- **Date:** 27 November 2026. **Owner:** TV2. **Branch:** `tv2/phase2-severity` (from master `558a6b1`).
- **Plan, phase 2 (Giai đoạn 2), TV2:** finish the generator for 3 seen + 2 unseen families, define the 3 severities, check the
  deterministic seed. Deliverables: `corruptions.py`, `transforms.py`, and the corruption parameter table (bảng thông số nhiễu).

## Deliverables

| Item | Status | Where |
| --- | --- | --- |
| Generator: 3 seen + 2 unseen families | Done (phase 1), unchanged. 49 TV2 tests pass | `rgmfa/data/corruptions.py`, `rgmfa/data/transforms.py` |
| 3 severities per family | **Suite v2**: seen levels recalibrated on B0; unseen levels re-chosen by SSIM matching | `configs/corruptions/eval_suite.yaml` |
| Training ranges | Moved with the levels | `configs/corruptions/train_seen.yaml` |
| Deterministic seed | Same machine: yes. Cross-machine: v1 and v2 match TV3's laptop (27/11, 28/11); Kaggle still to check | `scripts/preview_corruptions.py`, `scripts/verify_data.py` |
| Parameter table | Generated from the yaml; `corruption_table.py --check` in CI fails if it is stale | `results/tables/corruption_parameters.{md,csv,tex}` |
| Calibration evidence | B0 sweep, B0 at the v2 levels, unseen candidates, PSNR/SSIM, preview grid | `results/tables/severity_calibration_b0.csv`, `severity_suite_b0.csv`, `unseen_calibration.csv`, `corruption_calibration.csv`, `results/figures/corruption_preview.png` |

New scripts:
- `scripts/calibrate_severity.py` scores B0's val accuracy over a severity grid. It refuses unseen families and models trained with
  corruptions, and uses the evaluation pixel path (decode → resize → `corruptions.apply` with the suite seed → normalise → fp32).
- `scripts/calibrate_unseen.py` picks the unseen levels without a model. It computes PSNR/SSIM of every candidate level on the
  same 450 val images as `preview_corruptions.py`, and chooses, per level, the candidate whose mean SSIM is closest to the
  seen families' mean SSIM.
- `scripts/corruption_table.py` writes the parameter table. It refuses to run when the evidence CSVs hold other levels than the yaml.

## Seen severities (protocol §2: B0 val accuracy)

The v1 levels were unbalanced. TV3's B0 (`runs/B0_seed42`, clean val 96.16 %) lost the following, in pp:

| v1 | gaussian_noise (σ .03/.07/.12) | gaussian_blur (σ .8/1.6/2.4) | jpeg (q 80/50/20) |
| --- | --- | --- | --- |
| L1 / L2 / L3 | 14.4 / 62.1 / 83.3 | 3.0 / 22.0 / 41.8 | 0.2 / 1.2 / 9.3 |

Q 80 is above the source JPEGs' quality (≈75), so v1's JPEG L1 did almost nothing. The seen mean was driven by noise.

**Method.** I scored B0 on all 6,296 val images over a grid of 13–18 values per seen family (`severity_calibration_b0.csv`).
The target was a B0 drop of **5 / 20 / 40 pp** at L1 / L2 / L3, i.e. mild, moderate and severe, with L3 well above chance (2.2 %).
These targets are close to v1's blur levels, the only v1 family with a sensible progression. I interpolated each family's level at
each target and rounded it. The sweep reproduces TV3's evaluator at the v1 levels: clean 96.16 % and noise σ .03 at 81.73 % are
identical, and σ .07 gives 34.04 % against 34.07 % on TV3's RTX 2050.

| v2 | Parameter | L1 | L2 | L3 | B0 val acc (%) | B0 drop (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| gaussian_noise | σ | 0.02 | 0.035 | 0.05 | 91.95 / 74.43 / 55.51 | 4.2 / 21.7 / 40.6 |
| gaussian_blur | σ (px) | 0.9 | 1.5 | 2.3 | 91.66 / 77.40 / 57.16 | 4.5 / 18.8 / 39.0 |
| jpeg | quality | 25 | 14 | 9 | 90.90 / 76.21 / 57.59 | 5.3 / 19.9 / 38.6 |

The spread between families within a level is now ≤ 3.0 pp (v1: 14 / 61 / 74 pp).
At epoch 24, B0's seen mean is **74.76 %** and its selection score **0.8546** (v1: 69.79 % and 0.8297).

**Training ranges** (`train_seen.yaml`) run from the mildest value that costs B0 about 1 pp up to L3:
noise σ [0.015, 0.05] (v1 [0.02, 0.12]), blur σ [0.6, 2.3] (v1 [0.5, 2.4]), JPEG q [9, 50] (v1 [20, 90]).
*Update 29/11: JPEG later narrowed to q [9, 30] (`train_seen.yaml` v3), see `docs/tv2-phase3.md` finding 1.*
A new test checks that every seen eval level lies inside its training range.

## Unseen families (protocol §2: no model, image statistics + visual check)

The unseen set stays as in the plan: motion blur plus uniform haze, with no third family and no spatially varying haze.
The v1 levels (motion blur 5 / 9 / 15, haze 0.10 / 0.25 / 0.40) were set by hand in the scaffold commit, with no derivation recorded.

**Rule.** At each level, the unseen level is the candidate whose mean SSIM to the clean image equals the mean SSIM of the
three seen families at that level. `scripts/calibrate_unseen.py` measures this over 450 val images, for motion blur kernels 3–18
and haze opacities 0.02–0.70 in steps of 0.01.

SSIM decides rather than PSNR because a uniform veil mostly shifts intensity toward the airlight. PSNR punishes that offset
although little structure is lost, so PSNR-matched haze (≈0.05 / 0.08 / 0.11) would be almost invisible. Using one criterion
for both families keeps the rule simple.

| Level | Seen SSIM mean (range) | Seen PSNR range (dB) | motion_blur: kernel → SSIM / PSNR | haze: opacity → SSIM / PSNR |
| --- | --- | --- | --- | --- |
| L1 | 0.897 (0.880–0.923) | 31.3–34.0 | **5** → 0.906 / 31.9 | **0.26** → 0.894 / 18.7 |
| L2 | 0.793 (0.750–0.819) | 28.8–29.1 | **8** → 0.785 / 28.1 | **0.41** → 0.796 / 14.7 |
| L3 | 0.689 (0.628–0.755) | 26.1–27.1 | **11** → 0.699 / 26.4 | **0.55** → 0.688 / 12.2 |

- **Motion blur 5 / 8 / 11** (v1 5 / 9 / 15). PSNR agrees as well: L1 and L3 are inside the seen PSNR range, and L2 is 0.7 dB below it.
  v1's kernels 9 and 15 (SSIM 0.756 and 0.622) were harsher than the seen families at L2 and L3.
- **Haze 0.26 / 0.41 / 0.55** (v1 0.10 / 0.25 / 0.40). v1 haze was milder than every seen family by SSIM (0.976 / 0.900 / 0.803).
- **Visual check** (`results/figures/corruption_preview.png`, 8 val images):
  - noise is barely visible even at L3, yet costs B0 40 pp: B0 is noise-fragile;
  - JPEG L3 (q 9) shows 8×8 blocking and colour bleeding;
  - motion blur L3 is about as destructive as Gaussian blur L3;
  - haze L3 washes the scene out but leaves it readable.

## Determinism

- `preview_corruptions.py`: the same key gives identical output for all 15 conditions, and another seed gives different noise.
- **Suite v2 fingerprint on this laptop:** `43fa43b7767436f15de96bd8454934173a42c57ca9e1068370ff588bacdcd332`
  (16 val probe images; Pillow 13.0.0, OpenCV 5.0.0.93, NumPy 2.5.4, libjpeg-turbo 3.2.0).
  The v1 fingerprint `415b41fe…5d62` matched TV3's laptop on 27/11, and the v2 fingerprint matched it on 28/11 (review below).
  Kaggle is still to be checked with `python scripts/verify_data.py`. The fingerprint is written into the yaml at the design freeze.

## Findings and actions for the team

1. **TV3: start every two-view run (B1, B2, λ grid, A0–A2, P) on suite v2.** `best.pt` is chosen on the seen val conditions,
   so runs selected under v1 are not comparable. Pull this branch first.
2. **TV3: B0.** I did not touch `runs/B0_seed42/`, because the evaluator refuses to overwrite `eval_val.json`.
   The v2 scores of B0's `best.pt` (epoch 24) come from `scripts/calibrate_severity.py --suite-levels`.
   I also checked them with `scripts/evaluate.py` in a scratch copy of the run. To update the run folder:
   - move all four v1 artifacts to a `suite_v1/` subfolder: `eval_val.json`, `eval_val_conditions.csv`,
     `eval_val_per_class.csv` and `predictions_val.npz`. The evaluator refuses to overwrite any of them, and it checks
     the `.npz` only when it writes, after the full inference. The reports read only `runs/*/eval_val.json`, so the
     subfolder is ignored;
   - run `python scripts/evaluate.py --run runs/B0_seed42 --split val`.

   Re-selecting the epoch under v2 would need a retrain, since only epochs 24 (`best.pt`) and the last (`last.pt`) are kept.
   The v1 selection score was flat over the last four epochs, so epoch 24 is a reasonable B0 under v2 as well.
3. **TV4: stale paper text.**
   - `paper/sections/05_results.tex` quotes v1 SSIM (L3: noise 0.324, JPEG 0.859). The v2 values are 0.628 and 0.755.
   - `paper/calibration.pdf` should be regenerated from the new `corruption_calibration.csv` (`scripts/make_figures.py --calibration`).
   - `results/tables/corruption_parameters.tex` (`tab:corruptions`) is ready for the Experimental Setup section.
4. **Everyone:** after pulling, run `python scripts/verify_data.py` and compare the printed v2 fingerprint with the one above.
5. **Still open, unchanged since phase 1:** team confirmation of the duplicate rule (protocol §1) and of the §2 calibration rule.
   The 5 / 20 / 40 pp targets are also a TV2 choice that the team should confirm before the freeze.

## Review (28 November 2026, TV3)

Plan check: the phase 2 tasks and deliverables are complete (generator, 3 severities, seed check, `corruptions.py`,
`transforms.py`, parameter table). The 15/11 date slipped to 27/11 because the seen calibration needed B0, which finished on 26/11.

Reproduced on TV3's laptop (RTX 2050):
- `verify_data.py`: the v2 fingerprint is `43fa43b7…cdcd332`, the same as above.
- `calibrate_severity.py --suite-levels` on B0: 8 of 9 seen conditions are identical, and blur L3 differs by 1 image
  (57.18 % against 57.16 %).
- `evaluate.py` on a scratch copy of B0 under v2: seen 74.76 %, selection 0.8546, within 2 images per condition of the sweep.
- The sweep interpolation gives every chosen level after rounding, the evidence CSVs agree with each other and with the
  yaml, and the full test suite passes.
- Protocol: no model is scored on an unseen family; `calibrate_severity.py` refuses unseen families and corruption-trained models.

Accepted (decision log, 2026-11-28):
- the training ranges, so noise trains up to σ 0.05 instead of 0.12;
- the unseen set of motion blur + uniform haze, with no third family.

Changed in review:
- the B0 re-evaluation steps above now move `predictions_val.npz` too;
- the generated caption and `.md` say how the levels were calibrated: B0 drop 5 / 20 / 40 pp, not ImageNet-C severities,
  so B0's seen val accuracy is a target, not a result;
- `corruption_table.py --check` plus a test: CI fails when the committed table or calibration evidence no longer matches
  the yaml, and when the yaml's unseen levels are not the ones `calibrate_unseen.py` selected.
