# TV2 phases 4 and 5: final corruption protocol and check before the test

- **Date:** 11 December 2026, after the design freeze and before the test evaluation.
- **Owner:** TV2. The work was done by TV3 at the team leader's request.
- **Plan, phase 4 (21–24/11), TV2:** verify the severities, check the number of images in each condition, fix the corruption suite. Deliverable: the final corruption protocol.
- **Plan, phase 5 (25–27/11), TV2:** a last check of the test corruptions, manifests, seed and reproducibility. Deliverable: the confirmed test protocol.

**Result: the suite and the test images are ready for the test evaluation.** `scripts/check_test_suite.py` gives 10 PASS, 0 FAIL and 1 INFO ([report](../results/tables/test_suite_check.md)). It loads no model, so it computed no accuracy on a test image or an unseen family.

## What was checked

| Plan task | Result |
|---|---|
| Fix the suite | v2 is frozen with fingerprint `43fa43b7…cdcd332`, and this machine reproduces it. Filling in the fingerprint on 9 December changed the file's hash and nothing else: without that line it is the file that all 21 validation runs recorded |
| Images per condition | Validation: 21 runs × 10 conditions × 6,296 images, as scored. Test: 16 conditions × 6,298 images = 100,768 predictions per run |
| Manifests | All 31,500 files match `manifest.csv`, the 6,298 test images among them |
| Test corruptions, seed, reproducibility | All 15 corruptions on 450 test images: right format, every image changed, the same bytes on a second call and in another process |
| Severity | Seen levels below; on test images every condition's mean SSIM is within 0.008 of its calibration value |

## Severity of the seen levels

The levels were set so that B0 loses about 5, 20 and 40 pp of validation accuracy, using one B0 run on a laptop. This is B0's loss over the three final seeds trained on molab, as mean (lowest to highest), in pp:

| Family | L1 (target 5) | L2 (target 20) | L3 (target 40) |
|---|---|---|---|
| Gaussian noise | 3.6 (2.5–4.3) | 18.1 (15.2–21.3) | 37.4 (34.4–43.3) |
| Gaussian blur | 4.1 (3.6–4.6) | 16.6 (14.9–18.7) | 38.7 (37.2–41.3) |
| JPEG | 5.3 (4.9–5.9) | 20.1 (17.0–21.9) | 42.1 (38.7–44.2) |

- The targets hold on average to within 3.4 pp. One B0 seed differs from another by up to 9 pp at L3, so a calibration on one run cannot be closer than that.
- The families are a little less equal than the calibration said: they differ by 1.8, 3.4 and 4.7 pp at L1, L2 and L3, against at most 3.0 pp before. JPEG is the hardest at every level. That fits the runs: the worst seen condition is JPEG L3 in 20 of the 21.
- **The levels stay as they are.** They are frozen, and changing them would make all 21 runs incomparable. The paper should call them "approximately matched" and give this table.

## Severity of the unseen levels

Motion blur and haze were matched to the seen families by mean SSIM, without any model. The match also holds on test images: at each level both lie inside the range of the three seen families, at most 0.009 from their mean.

| Mean SSIM, test images | L1 | L2 | L3 |
|---|---|---|---|
| Seen families, range | 0.881–0.921 | 0.751–0.820 | 0.630–0.756 |
| Motion blur | 0.903 | 0.783 | 0.691 |
| Haze | 0.897 | 0.799 | 0.692 |

Haze has a much lower PSNR than every other condition (12 to 19 dB against 26 to 34 dB), because a uniform veil shifts all intensities. SSIM hardly sees that shift. So "equal severity" means equal structural similarity here, not equal difficulty for a model, and the paper should say so.

## Final corruption protocol

The authority is [protocol.md](protocol.md) §2; the parameter table is [corruption_parameters.md](../results/tables/corruption_parameters.md).

| Family | Group | Parameter | L1 | L2 | L3 |
|---|---|---|---|---|---|
| Gaussian noise | seen | σ on [0, 1] | 0.02 | 0.035 | 0.05 |
| Gaussian blur | seen | σ in pixels | 0.9 | 1.5 | 2.3 |
| JPEG | seen | quality | 25 | 14 | 9 |
| Motion blur | unseen | kernel length in pixels | 5 | 8 | 11 |
| Haze | unseen | veil opacity | 0.26 | 0.41 | 0.55 |

1. Decode, resize 256 → 224 without a crop, corrupt the 8-bit image, then normalise with the ImageNet mean and SD.
2. The noise and the motion angle come from a generator keyed by image ID, family, level and the evaluation seed 2026. Every model and every training seed sees the same corrupted image.
3. A test evaluation scores 16 conditions (clean and 15 corrupted) on all 6,298 test images. Seen and unseen families are reported separately.
4. A machine may evaluate only if it reproduces the fingerprint. The evaluator checks this before it scores an image.

## Still open

- **Paper (TV2, phase 6):** the Dataset, Preprocessing and Corruption Protocol sections should use the two severity tables above.
- **Known limits, for the paper:** motion blur is related to Gaussian blur, which is a training corruption; haze is a uniform veil; the split lists do not group images by location.

## Reproduce

```sh
python scripts/check_test_suite.py      # about 1 minute; needs the images
```
