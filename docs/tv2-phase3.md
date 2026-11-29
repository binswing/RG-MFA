# TV2 Phase 3: final dataset audit and corruption test report

- **Date:** 29 November 2026. **Owner:** TV2. **Branch:** `tv2/phase3-checks` (from master `0fe5a00`).
- **Plan, phase 3 (Giai đoạn 3), TV2:** check the input data, the normalisation, the split and sample corrupted images,
  and make sure train and test do not leak. Deliverables: the final dataset audit and a corruption test report.

## Deliverables

| Item | Result | Where |
| --- | --- | --- |
| Final dataset audit | Re-run on 29/11 over all 31,500 images. Identical to the 15/11 audit except one corrected EDA line. 0 problems, 0 unresolved cross-split duplicates | `results/tables/dataset_audit.md`, `dataset_audit.csv`, `dataset_duplicates.csv` |
| Corruption test report + pipeline check | **31 PASS, 0 FAIL, 2 INFO**, on the real images and the real experiment configs | `results/tables/pipeline_check.md` (+ `.json`) |
| Sample images | Eval conditions (suite v2) and, new, the training inputs of the two-view models | `results/figures/corruption_preview.png`, `results/figures/train_two_view_samples.png` |
| Tool | `scripts/check_pipeline.py`: runs every check below; exit code 1 on any failure | |
| CI tests | Normalisation is exactly invertible; train augmentation is only flips/rotations of the eval pixels | `tests/test_data_pipeline.py` |
| Training JPEG range | q [9, 50] → **[9, 30]** (`train_seen.yaml` v3, finding 1) | `configs/corruptions/train_seen.yaml`, `results/tables/corruption_parameters.*` |

The check builds datasets the way the trainer and the evaluator do (`build_train_dataset`, `condition_datasets`).
It runs no model and decodes no test image: the test split appears only through its list and the manifest.
Only the audit decodes test images, to check the files and duplicates, never to score them.

## Results

**Splits** (12 checks, all PASS):
- the six files match `SHA256SUMS`;
- 18,900 / 6,296 / 6,298 images, each split with all 45 classes (train 391–460, val 117–178, test 115–169 per class; not stratified);
- lists sorted with no duplicate lines, and no image ID in two splits;
- the 6 exclusions (val 4, test 2) are in no split, and train was never changed;
- the manifest agrees with the lists, and the data version is `8623eb00…a31e`.

**Train/test leakage:**
- **Content:**
  - no file is shared across splits (sha256);
  - the final audit finds 6 likely cross-split duplicate pairs (sha256, or pHash ≤ 4 over 8 flips/rotations with MAE ≤ 10);
  - all 6 have their later-split member excluded: 0 unresolved.
- **Procedure:**
  - no `DESIGN FREEZE` row yet, and the evaluator refuses both the test split and unseen families before loading anything;
  - the test-access log is empty;
  - all 9 experiment configs train on the train split only, with `train_seen.yaml` (seen families) or no corruption,
    the v2 eval suite, selection on clean + seen val, and the full train split;
  - `RandomSeenCorruption` refuses `motion_blur` and `haze`;
  - the trainer validates on clean + the 9 seen conditions only.

**Input data** (real train and val images):
- 64 train items (both views) and 64 val items are float32 `[3,224,224]` and finite;
- each item's label is the index of its ID's class in `classes.txt`.

**Normalisation:**
- fixed ImageNet mean/std, applied once: no second normalisation or fitted statistics in the model or trainer code;
  the ResNet stem receives the dataset tensor;
- the inversion is exact: every pixel of 100 val images comes back after normalise → invert → round;
- normalised clean val has channel means −0.52 / −0.34 / −0.29 and std 0.87 / 0.80 / 0.81. That is the expected range:
  RESISC45 is darker than ImageNet (train RGB mean 0.368 / 0.381 / 0.343, audit EDA). A missing /255 or a double
  normalisation would fall far outside it.

**Augmentation and views:**
- every augmented train image is one of the 8 flips/rotations of the eval pixels, so there is no crop, scale or colour change;
- the corrupted view is exactly the corruption of the clean view's flipped/rotated pixels (max difference 0).

**Corrupted samples** (corruption test report):
- **Eval conditions** (all 15, on 200 val images):
  - uint8 224×224, input untouched, every image changed, and the same bytes on a second call;
  - the mean pixel change grows L1 < L2 < L3 for every family. Per image the order holds 100 % of the time, except motion
    blur at 96 %: its angle is redrawn per level, and a blur along an image's dominant direction changes it less;
  - noise L2, blur L3 and JPEG L3 give identical tensors across global seeds and between the main process and 2 spawned
    DataLoader workers (Windows spawn);
  - the suite v2 fingerprint is `43fa43b7…cdcd332`, the value recorded for the TV2 and TV3 laptops.
- **Training corruption:**
  - 30,000 draws from `train_seen.yaml` give only seen families, 33.0 / 33.7 / 33.2 % each, every level inside its range;
  - the corruption follows the torch seed: the same seed gives identical images, and another seed gives different ones.

## Findings for the team

1. **The training mix of JPEG was much milder than noise and blur. Decided 29/11: JPEG range narrowed to q [9, 30]**
   (`train_seen.yaml` v3, decision log). These are the shares of draws at least as severe as each eval level, from 30,000 draws:

   | Family | Range | ≥ L1 | ≥ L2 | ≥ L3 |
   | --- | --- | --- | --- | --- |
   | gaussian_noise | σ [0.015, 0.05] | 85.5 % | 42.5 % | 0.0 % |
   | gaussian_blur | σ [0.6, 2.3] | 82.2 % | 47.0 % | 0.0 % |
   | jpeg, before (v2) | q [9, 50] | 39.2 % | 13.7 % | 1.2 % |
   | **jpeg, now (v3)** | **q [9, 30]** | **79.1 %** | **25.7 %** | **2.3 %** |

   - Sampling is uniform in the parameter. With [9, 50], 61 % of JPEG draws fell at q 26–50, which cost B0 less than 5 pp
     (q 30: 3.5 pp; q 50: 1.2 pp). In the training-input figure, those draws (q 33, q 37) looked almost identical to the clean view.
     With the same random draws, v3 gives q 22 and q 24.
   - JPEG now matches noise and blur at L1. It is still lower at L2 (26 % against 43–47 %), because q 14 sits near the strong end of the range.
   - For JPEG only, this deviates from the ≈1 pp lower-end rule: q 30 costs B0 3.5 pp.
   - L3 is the end of every range, so training almost never sees L3 itself. This follows from the accepted rule; it is not a bug.
   - The other options were to keep [9, 50] or to sample every family uniformly in B0-drop severity.
   - The change was made before any two-view run: B1, B2, A*, P are all still `planned` in `experiments/index.csv`.
   - Run metadata (`meta.json`) records the eval suite's version and fingerprint, but not `train_seen.yaml`. A run is tied to
     this file only through its git commit, so the yaml now has a `version` field. Suggestion for TV3 (`rgmfa/utils/runlog.py`):
     also log the sha256 of the training corruption config.
2. **Fixed:** `scripts/audit_dataset.py` printed "JPEG L1 is q=80" (v1). It now reads the levels from the suite yaml (v2: q 25 / 14 / 9).
3. **Still open:**
   - the suite fingerprint on Kaggle (`python scripts/verify_data.py` there);
   - team confirmation of the duplicate rule, the §2 calibration rule and the 5 / 20 / 40 pp targets.

## Not covered

- Duplicate screening finds copies and flipped/rotated copies, not other views of the same site, which the source
  lists cannot group geographically. The paper's limitations already say this.
- GPU nondeterminism (cuDNN) is outside the data layer. The data pipeline itself is byte-deterministic.

## Reproduce

```
python scripts/audit_dataset.py --max-hamming 4     # final audit, about 6 min (decodes and hashes all 31,500 images)
python scripts/check_pipeline.py                    # pipeline check + corruption test report, about 3 min
```

## Review (30 November 2026, TV3)

Plan check: the phase 3 tasks and deliverables are complete (inputs, normalisation, split, corrupted samples, leakage;
final audit and corruption test report). The Kaggle fingerprint and the team confirmations are still open.

Reproduced on TV3's laptop (RTX 2050): `check_pipeline.py` gives 31 PASS, 0 FAIL, 2 INFO, and every check, table and
statistic is identical to the committed report, so the data pipeline agrees across the two machines. The full test suite passes.

Accepted (decision log, 2026-11-30): `train_seen.yaml` v3, JPEG q [9, 30].

Changed in review (`scripts/check_pipeline.py`):
- The test/unseen refusal checks call `evaluate()` on a run folder that does not exist, not on `runs/B0_seed42`. If the
  freeze guard ever regressed, the check now fails at the missing checkpoint instead of scoring B0 on test images.
  This was tested by bypassing the guard: FAIL, no file written.
- The report records whether the tree had uncommitted changes, plus the version and line-ending-independent sha256 of
  both corruption configs. The committed report had said "commit `0fe5a00`" although it was produced with the
  uncommitted v3 yaml.
- `--root` now applies to every section and to the figure. Section 3 and the figure used to read the configs' data path.

Found and fixed in review, before any run is split across machines:
- **Problem.** On Windows, git checks the corruption configs out with CRLF line endings (`core.autocrlf`). The evaluator
  recorded the raw sha256 of `eval_suite.yaml`, so the same commit gave `b18f8c…` on Windows and `5bdc98…` on Linux or Kaggle.
  The report tools refuse to combine runs whose suite hash differs, so laptop runs and Kaggle runs could not have been
  reported together.
- **Shared helper.** `rgmfa.data.splits.text_sha256` hashes a text file with LF line endings. It gives the same value on
  every OS, and for an LF file it equals the plain sha256.
- **Where it is used.** The evaluator hashes the suite, classes and split list with it (the classes and split hashes are
  unchanged, since those files are LF everywhere), and `make_figures.py` checks the suite with it. `check_pipeline.py`
  uses it too.
- **Run metadata.** Every run's `meta.json` now also records the eval suite's sha256 and the training corruption config
  (`train_corruption`: path, version, sha256), the suggestion in finding 1.
- **Tests.** CRLF and LF copies give one hash; the evaluator records the same suite hash for both; run metadata records both configs.
- **B0.** Its committed v2 report carries the old Windows hash (`b18f8c…`), so it is re-scored in place with the fixed
  evaluator. A dry run on a scratch copy recorded `5bdc98…` and gave identical metrics and per-condition results.
