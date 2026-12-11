# TV3 phase 5: final test results

- **Date:** 11 December 2026. **Owner:** TV3. All numbers come from the test split, scored once per run.
- **Outputs:** [results/test/](../results/test/README.md). **Rules:** [protocol.md](protocol.md) §3 and §5, frozen before the test.

## Answers by the frozen rules

| Question | Result | Verdict |
|---|---|---|
| **H1:** does P beat B2 on the unseen corruptions? | +0.62 pp, 95 % interval +0.41 to +0.83 | **Supported** |
| **H3:** does P beat A2 on the unseen corruptions? | +0.68 pp, 95 % interval +0.48 to +0.86 | **Supported** |
| **H4:** does P lose at most 1.0 pp of clean accuracy against B2? | −0.14 pp | **Met** |
| **Agreement check:** may H3 be read as evidence about agreement? | Largest change of P's mean agreement: −0.037 (haze, layer2) and −0.017 (motion blur, layer2); threshold 0.015 | **Yes** |

**These verdicts need the limits below. Both belong in the abstract and the conclusion, not only in the limitations section.**

## Limits of the result

1. **It depends on the training seed.** The frozen interval resamples images and keeps the three trained seeds. It says how sure the result is for these models, not for newly trained ones.

   | P minus B2, unseen | Seed 42 | Seed 123 | Seed 2026 | Interval over images and seeds |
   |---|---|---|---|---|
   | pp | +1.82 | **−1.04** | +1.08 | −1.00 to +1.82 |

   P wins at two seeds and loses at one. When the seeds are resampled too, the interval includes zero, for P against A2 as well (+1.41, −0.13, +0.75; −0.11 to +1.40). Three seeds are too few to settle this.
2. **The gain over B2 comes from haze alone:** +1.23 pp on haze, +0.01 pp on motion blur and −0.19 pp on the seen corruptions. Over all 15 corruptions P is 0.14 pp ahead, far from the plan's internal goal of +2 pp.
3. **P is hardly better than B1,** which has no consistency loss and no new head: +0.24 pp on the unseen corruptions (+0.98, −1.38, +1.11 over the seeds) and −0.07 pp on haze. This comparison was not planned, so it is exploratory.
4. **On haze, plain B0 has the highest mean.** B0 reaches 83.9 %, P 82.1 %, B1 82.1 % and B2 80.8 %. B0 beats B1, B2, A0, A1 and A2 at every seed, but P only at seed 123 (by 6.19 pp); at seeds 42 and 2026 P is ahead by 0.01 and 0.59 pp. Training on noise, blur and JPEG costs accuracy on haze, and the consistency loss costs more (B2 against B1: −1.31 pp). P wins back what B2 loses; it does not make the model robust to haze.
5. **The agreement threshold was lowered from 0.05 to 0.015 before the test** ([decisions.md](decisions.md)). With 0.05 the check would have failed, and H3 would count as uninformative about agreement. The change was made before any test result existed, and the paper has to mention it. The shift of 0.037 is small next to the spread between images (SD 0.13–0.18).

## All models

Accuracy in %, mean ± SD over seeds 42, 123 and 2026.

| Model | Unseen (primary) | Seen | All 15 corruptions | Clean | Worst condition |
|---|---|---|---|---|---|
| B0 | 78.90 ± 1.80 | 74.90 ± 0.84 | 76.50 ± 0.97 | 95.33 ± 0.28 | 53.28 ± 1.10 |
| B1 | 84.80 ± 0.78 | 94.03 ± 0.08 | 90.34 ± 0.35 | 95.51 ± 0.06 | 70.54 ± 2.39 |
| B2 | 84.41 ± 0.90 | **94.19 ± 0.10** | 90.28 ± 0.34 | 95.56 ± 0.19 | 67.93 ± 2.51 |
| A0 | 84.53 ± 0.43 | 94.17 ± 0.15 | 90.31 ± 0.08 | 95.48 ± 0.33 | 68.94 ± 1.21 |
| A1 | 84.57 ± 0.49 | 94.16 ± 0.06 | 90.32 ± 0.22 | **95.57 ± 0.14** | 69.42 ± 1.60 |
| A2 | 84.36 ± 0.35 | 94.02 ± 0.17 | 90.15 ± 0.24 | 95.48 ± 0.17 | 68.37 ± 0.08 |
| **P** | **85.03 ± 0.62** | 94.00 ± 0.14 | **90.42 ± 0.23** | 95.43 ± 0.12 | 70.09 ± 1.96 |

**Ablation on the unseen corruptions**, later model minus earlier one (`stats.py`; every row except the last two is exploratory):

| Step | Δ unseen (pp) | 95 % interval, images |
|---|---|---|
| B0 → B1, corruption augmentation | +5.90 | +5.57 to +6.23 |
| B1 → B2, consistency loss | −0.38 | −0.53 to −0.24 |
| B2 → A0, projection head | +0.12 | −0.08 to +0.31 |
| A0 → A1, uniform multi-scale fusion | +0.04 | −0.17 to +0.25 |
| A1 → A2, learned gate | −0.22 | −0.42 to −0.01 |
| A2 → P, agreement | +0.68 | +0.48 to +0.86 |
| B2 → P, full method | +0.62 | +0.41 to +0.83 |

Cost (H5): P has 1.3 % more parameters than B2 and takes 0.6 % more time at batch 64, 5–7 % more at batch 1 ([tv4-phase4.md](tv4-phase4.md)).

## What the paper may say

- **Yes:** "Under the pre-specified rule, RG-MFA improves unseen-corruption accuracy over the consistency-trained baseline by 0.62 pp (95 % image-bootstrap interval 0.41 to 0.83) and over the same gate without agreement by 0.68 pp. The gain comes from haze, reverses at one of three seeds, and does not exclude zero when training seeds are resampled."
- **Yes:** corruption augmentation gives almost all of the robustness; the consistency loss helps slightly on seen corruptions (+0.16 pp) and hurts on unseen ones.
- **No:** "RG-MFA is robust to haze", "RG-MFA outperforms all baselines", "significant" without naming the interval, or a claim about all corruptions.

## How the test was run

- molab job 05 (`scripts/run_test.py`) at commit `10210b2`, clean tree: 21 runs in 25.6 minutes, exit code 0. The job scores the test split only after a rehearsal on validation has passed.
- Every run: 16 conditions × 6,298 images, the frozen checkpoint (sha256 checked against the validation report and the stored file), the pinned suite fingerprint.
- `DL-261/rgmfa-runs` has exactly 21 commits since the freeze, one per run. No result was replaced.
- The first start on molab failed on the Hugging Face token while downloading the first checkpoint for the rehearsal. It loaded no image.
- The unseen means were recomputed from the prediction files, independently of the team's scripts, and agree.

## Rebuild

The 21 `predictions_test.npz` are in git, in `runs/<run>/` (copies of `molab/` in `DL-261/rgmfa-runs`):

```sh
python scripts/aggregate_results.py --split test --efficiency results/tv4_phase4/efficiency_gpu.csv --output-root <new folder>
python scripts/stats.py --a P --b B2 --split test --out P_vs_B2.json      # also P A2, and the ablation steps
python scripts/make_figures.py --split test --out <new folder> --model P --baseline B2 --data-root data/raw/NWPU-RESISC45 --efficiency results/tv4_phase4/efficiency_gpu.csv
python scripts/seed_sensitivity.py --split test --pairs P:B2 P:A2 P:B1 B2:B1 P:B0 B2:B0 --out seed_sensitivity.csv
python scripts/seed_sensitivity.py --agreement <figures folder>/gate_distribution.csv --out agreement_check.csv
```
