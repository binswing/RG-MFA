# Evaluation protocol (pre-registered)

Freeze this file at the design freeze. Every later change goes into `decisions.md` with its reason.
Items marked **(proposed)** are defaults from the plan review: confirm or change them at the 20/11 review, **before** the pilot results come in.

## 1. Data

- Split: TorchGeo / Neumann et al. 60/20/20 lists (18,900 / 6,300 / 6,300) minus the duplicate exclusions below:
  **18,900 train / 6,296 val / 6,298 test**.
- Manifest SHA256 (data version, logged by every run): `8623eb0073ba0a5084d6d51ea51853bc3a0d873582343e954718b165505da31e`
  (`data/splits/manifest.csv`, 2026-11-15). The split lists are not class-stratified (test: 115–169 images per class).
- Cross-split duplicates (adopted 2026-11-15 by TV2, to be confirmed at the 20/11 review): a pair is a duplicate if the sha256 is identical,
  or if the pHash distance is ≤ 4 over the 8 flips/rotations of either image **and** the pixel MAE is ≤ 10 (64×64 grey, best flip/rotation),
  confirmed visually. In each cross-split pair, the member in the later split (train < val < test) is excluded; train never changes.
  Result: **6 images excluded** (4 val, 2 test, all same-label), giving 18,900 / 6,296 / 6,298 images.
  Two of the six are rotated copies (rot90, rot270), which the plain pHash missed.
  The list and its evidence are in `data/splits/exclusions.csv`, applied by `scripts/prepare_splits.py`. Report the count in the paper.
- Preprocessing: resize 256→224 (no crop), ImageNet mean/std, flips + rot90 for training only. Identical for every model.

## 2. Corruptions

- Seen (train + eval): `gaussian_noise`, `gaussian_blur`, `jpeg`.
- Unseen (eval only): `motion_blur`, `haze`, plus **(proposed)** one family of a *different* type (pixelate, contrast or fractal fog). Motion blur alone is weak evidence because it is also a blur.
- Eval levels: `configs/corruptions/eval_suite.yaml`, version `1`, fingerprint `<fill>`.
- Training samples continuous severities (`train_seen.yaml`), not the exact eval levels.
- Severity calibration **(proposed)**, done before the freeze. The two groups are calibrated differently because no model is
  evaluated on an unseen family before the freeze (§4):
  - **Seen families:** PSNR/SSIM (`scripts/preview_corruptions.py`) plus B0's val accuracy per family × level. Aim: at each
    level L1–L3 the three seen families cost B0 a similar amount of accuracy. Only B0 is used, only to set levels, never to compare methods.
  - **Unseen families:** PSNR/SSIM and a visual check of the preview grid only, with no model accuracy. Aim: each level falls in the
    seen families' range at the same level. When PSNR and SSIM disagree (haze is mostly contrast loss: low PSNR, high SSIM),
    record which one decided. Unseen accuracy is first computed after the freeze.
  - The levels are fixed at the freeze. Changing one later needs a new suite `version` and a `decisions.md` entry. An unseen level
    changed after its accuracy was seen is a post-hoc change: report the results of both suite versions.

## 3. Endpoints

| Role | Metric (test split) | Hypothesis |
|---|---|---|
| Primary **(proposed)** | Unseen-family mean top-1 accuracy | H1, H2 |
| Secondary | Seen mean, overall mean, clean accuracy, macro-F1 (clean / corrupted), worst condition | — |
| Guardrail | Clean-accuracy drop vs B2 ≤ 1.0 pp | H4 |
| Cost | Params, latency (batch 1 and 64), peak VRAM, training GPU-hours | H5 |

Why unseen is primary: the seen families are in the training distribution of every model from B1 to P, so seen accuracy mostly measures the augmentation, not the architecture.

## 4. Model selection (validation only)

- Checkpoint: best epoch by `mean(clean val acc, seen-corrupted val acc)`.
- Unseen families are **not evaluated on any split before the design freeze**.
- λ: grid {1, 4, 12} on B2 (seed 42) using the same metric; the chosen λ is reused for A0, A1, A1c, A2 and P.
- Head hyperparameters (latent 128, gate hidden 128) stay fixed. If anything is tuned, A2 and P get the same budget.
- Same epochs, optimizer, schedule, batch size and augmentation for every config.

## 5. Decision rules

Noise floor: one accuracy on the 6,298 test images at about 90% has a standard error of about 0.38 pp. Paired comparisons on the same images are tighter, but differences under about 0.5 pp should not be claimed without the test below.

- **H1 (P > B2), H3 (P > A2)** are *supported* only if the seed-mean difference on the primary endpoint is > 0 **and** the paired bootstrap 95% CI excludes 0 (resample image IDs, average over seeds; `scripts/stats.py`). Otherwise they are reported as *not supported*.
- **H4**: clean-accuracy drop of P vs B2 ≤ 1.0 pp (seed mean).
- **Agreement check before reading H3 (proposed):** P's agreement values start near 0, because h2, h3 and h4 come from
  separately initialised projections (measured −0.05 to 0.07 at initialisation). A2 vs P tests the agreement cue only if, after
  training, these values have moved away from 0 and differ between conditions. Report their distribution
  (`gate_distribution.csv` from `scripts/make_figures.py`). If they stay near 0, report A2 vs P as uninformative about agreement,
  not as evidence against it. The gate already receives [h2; h3; h4], so agreement adds an explicit cue, not new information.
- **Go/No-Go at the freeze** (plan 15.1) uses validation numbers only.

## 6. Test-set access log

| Date | Who | Command | Reason |
|---|---|---|---|
| | | | |
