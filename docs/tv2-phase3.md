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
