# TV4 Phase 4 — Ablation and configuration recommendation

The comparison uses the 21 molab validation runs on master `50ef2d1`: seven models at seeds 42, 123 and 2026, with 6,296 images per condition and corruption suite v2. TV4's independent seed-42 CPU inference remains a reproducibility check. Phase 4 uses the common molab accuracy results and times the corresponding seed-42 checkpoints on one laptop GPU. TV3 reviewed this report on 11 December and replaced the timing.

## Ablation

Mean difference in percentage points across matched seeds. Selection is the average of clean accuracy and mean accuracy over the nine seen conditions.

| Comparison | Component | Δ Clean | Δ Seen | Δ Selection |
|---|---|---:|---:|---:|
| B0 → B1 | Corruption augmentation | +0.090 | +19.537 | +9.814 |
| B1 → B2 | JS consistency | −0.005 | +0.081 | +0.038 |
| B2 → A0 | 128-d projection control | −0.180 | −0.181 | −0.180 |
| A0 → A1 | Uniform multiscale fusion | +0.122 | −0.080 | +0.021 |
| A1 → A2 | Learned gate | +0.026 | +0.074 | +0.050 |
| A2 → P | Agreement input | −0.026 | +0.052 | +0.013 |
| B2 → P | Full method | −0.058 | −0.135 | −0.096 |

Augmentation produces the largest seen-accuracy gain. The remaining effects are small. The 95% paired image bootstrap interval for P versus B2 is [−0.314, +0.041] pp on seen accuracy. P versus A2 gives [−0.112, +0.213] pp and P versus A1 [−0.046, +0.303] pp. All three intervals include zero. These intervals describe image sampling conditional on the three observed seeds. See the [ablation data](../results/tv4_phase3/tables/ablation.csv) and the paired analyses for [P vs B2](../results/tv4_phase3/stats/P_vs_B2.json), [P vs A2](../results/tv4_phase3/stats/P_vs_A2.json) and [P vs A1](../results/tv4_phase4/P_vs_A1.json).

The agreed seed-42 B2 grid selected **λ = 1** with a selection score of 95.630%, versus 95.335% at λ = 4 and 94.988% at λ = 12. Its margin over λ = 4 is 0.296 pp. A2 and P use the same **β = 0.25** gate-balance weight. Gate activity is present across the three scales, while the small clean-to-seen agreement shifts leave the agreement mechanism inconclusive on validation. See the [lambda grid](../results/tv4_phase4/lambda_grid.csv) and [TV1's diagnostics](tv1-phase4.md).

## Accuracy and cost

Accuracy is the three-seed validation mean. Timing uses the seed-42 checkpoints, whose sha256 match their `eval_val.json`. It covers the model's forward pass only, on an NVIDIA GeForce RTX 2050 laptop GPU with FP32 and 224 × 224 inputs: 21 repeats of 50 passes after 50 warm-up passes, median over repeats. The whole measurement was run twice ([first run](../results/tv4_phase4/efficiency_gpu.csv), [second run](../results/tv4_phase4/efficiency_gpu_repeat.csv)). Training GPU-hours are the three-seed means on molab.

| Model | Clean (%) | Seen (%) | Selection (%) | Params (M) | Batch 1 (ms/image), two runs | Batch 64 (ms/image), two runs | Peak memory, batch 64 (GiB) | Training GPU-hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 95.94 | 75.27 | 85.61 | 11.20 | 2.85 / 2.81 | 1.348 / 1.349 | 0.469 | 0.31 |
| B1 | 96.03 | 94.81 | 95.42 | 11.20 | 2.89 / 2.83 | 1.349 / 1.349 | 0.469 | 0.47 |
| B2 | 96.02 | 94.89 | 95.46 | 11.20 | 2.91 / 2.82 | 1.349 / 1.349 | 0.469 | 0.47 |
| A0 | 95.84 | 94.71 | 95.28 | 11.25 | 2.88 / 2.83 | 1.349 / 1.349 | 0.469 | 0.46 |
| A1 | 95.97 | 94.63 | 95.30 | 11.30 | 2.91 / 2.90 | 1.355 / 1.355 | 0.470 | 0.47 |
| A2 | 95.99 | 94.70 | 95.35 | 11.35 | 2.97 / 2.92 | 1.355 / 1.355 | 0.470 | 0.47 |
| P | 95.97 | 94.76 | 95.36 | 11.35 | 3.06 / 3.02 | 1.357 / 1.357 | 0.470 | 0.46 |

- **P costs little more than B2:** 0.6 % more time at batch 64, 5–7 % more at batch 1, 1.3 % more parameters and about the same memory. Cost is no strong reason to prefer either model.
- **B0, B1 and B2 are the same network**, so they show the measurement's error: they agree to 0.001 ms at batch 64. At batch 1 they range from 2.81 to 2.91 ms, and the SD between repeats is 0.07–0.40 ms, so differences below about 0.1 ms there mean nothing.
- **This replaces the first CPU timing** of 4 December. It timed one model after the other, and B0, B1 and B2 came out at 20, 52 and 33 ms per image. `scripts/benchmark_efficiency.py` now times all models in every repeat, starting from a different one each time, so a change in clock speed reaches all of them.
- Latency depends on the device. For the paper, all models must be timed on one machine.

## Configuration choice

On validation B2 leads P by 0.096 pp in selection and 0.135 pp in seen accuracy. This is case C of the plan's Go/No-Go rule (§15.1). Both gaps are inside the 0.5 pp noise floor, and P's clean deficit of 0.058 pp is within the 1.0 pp guardrail. The check of data, loss and design that case C asks for found no fault ([TV1's report, section 4](tv1-phase4.md#4-case-c-check-data-loss-and-design)).

TV4 proposed B2 as the validation choice on 4 December, with P kept as the research candidate. **The team leader chose P as the proposed method on 11 December** ([decision log](decisions.md)). Both options leave every configuration unchanged: P with leave-one-out agreement, latent width 128, gate hidden width 128, λ = 1 and β = 0.25; A2 at the same λ and β as the control for agreement; B2 at λ = 1 as the baseline. H1 and H3 are decided on the unseen families of the test split, after the design freeze. Until the test results are in, nothing supports saying that P is better than B2.

## Reproduce the measurements

Download the seed-42 `best.pt` files from `molab/` in `DL-261/rgmfa-runs` (README, "Checkpoint storage") into `runs/<run>/`. Close other programs first, and use one machine for all models.

```sh
python scripts/benchmark_efficiency.py --runs runs/B0_seed42 runs/B1_seed42 runs/B2_seed42 runs/A0_seed42 runs/A1_seed42 runs/A2_seed42 runs/P_seed42 --device cuda --batch-sizes 1 64 --out <new file>.csv
python scripts/aggregate_results.py --runs-dir runs --split val --efficiency <new file>.csv --output-root <new folder>
python scripts/stats.py --a P --b A1 --split val --runs-dir runs --out <new file>.json
```

`aggregate_results.py` refuses timings whose checkpoint sha256 does not match the evaluated run.
