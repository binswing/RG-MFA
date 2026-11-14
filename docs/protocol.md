# Evaluation protocol (pre-registered)

Freeze this file at the design freeze. Every later change goes into `decisions.md` with its reason.
Items marked **(proposed)** are defaults from the plan review: confirm or change them at the 20/11 review, **before** the pilot results come in.

## 1. Data

- Split: TorchGeo / Neumann et al. 60/20/20 lists: 18,900 train / 6,300 val / 6,300 test.
- Manifest SHA256: `98711fa6b2dfa3d2e2f0d08b6cff3b0e455fd74ca59e6f55a7e02d2d9a17488e` (`data/splits/manifest.csv`, 2026-11-14).
  The split lists are not class-stratified (test: 115–169 images per class).
- Cross-split near-duplicates (pHash distance ≤ 4): **(proposed)** remove the val/test member from evaluation and report the count.
  The audit (2026-11-14) found 4 such pairs, all same-label and visually confirmed. Removing them would affect 3 val images and 1 test image
  (`results/tables/dataset_duplicates.csv`).
- Preprocessing: resize 256→224 (no crop), ImageNet mean/std, flips + rot90 for training only. Identical for every model.

## 2. Corruptions

- Seen (train + eval): `gaussian_noise`, `gaussian_blur`, `jpeg`.
- Unseen (eval only): `motion_blur`, `haze`, plus **(proposed)** one family of a *different* type (pixelate, contrast or fractal fog). Motion blur alone is weak evidence because it is also a blur.
- Eval levels: `configs/corruptions/eval_suite.yaml`, version `1`, fingerprint `<fill>`.
- Training samples continuous severities (`train_seen.yaml`), not the exact eval levels.
- Severity calibration: PSNR/SSIM and B0 val accuracy per family × level (`scripts/preview_corruptions.py`), done before the freeze.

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

Noise floor: one accuracy on 6,300 images at about 90% has a standard error of about 0.38 pp. Paired comparisons on the same images are tighter, but differences under about 0.5 pp should not be claimed without the test below.

- **H1 (P > B2), H3 (P > A2)** are *supported* only if the seed-mean difference on the primary endpoint is > 0 **and** the paired bootstrap 95% CI excludes 0 (resample image IDs, average over seeds; `scripts/stats.py`). Otherwise they are reported as *not supported*.
- **H4**: clean-accuracy drop of P vs B2 ≤ 1.0 pp (seed mean).
- **Go/No-Go at the freeze** (plan 15.1) uses validation numbers only.

## 6. Test-set access log

| Date | Who | Command | Reason |
|---|---|---|---|
| | | | |
