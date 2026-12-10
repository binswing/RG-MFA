# TV4 Phase 4 — Ablation and configuration recommendation

The comparison uses the 21 molab validation runs on master `50ef2d1`: seven models at seeds 42, 123 and 2026, with 6,296 images per condition and corruption suite v2. TV4's independent seed-42 CPU inference remains a reproducibility check. Phase 4 uses the common molab accuracy results and benchmarks the corresponding seed-42 checkpoints on one local CPU.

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

Augmentation produces the largest seen-accuracy gain. The remaining effects are small. The 95% paired image bootstrap interval for P versus B2 is [−0.314, +0.041] pp on seen accuracy. P versus A2 gives [−0.112, +0.213] pp. Both intervals include zero. These intervals describe image sampling conditional on the three observed seeds. See the [ablation data](../results/tv4_phase4/ablation.csv) and paired analyses for [P vs B2](../results/tv4_phase3/stats/P_vs_B2.json) and [P vs A2](../results/tv4_phase3/stats/P_vs_A2.json).

The agreed seed-42 B2 grid selected **λ = 1** with a selection score of 95.630%, versus 95.335% at λ = 4 and 94.988% at λ = 12. Its margin over λ = 4 is 0.296 pp. A2 and P use the same **β = 0.25** gate-balance weight. Gate activity is present across the three scales, while the small clean-to-seen agreement shifts leave the agreement mechanism inconclusive on validation. See the [lambda grid](../results/tv4_phase4/lambda_grid.csv) and [TV1's diagnostics](https://github.com/binswing/RG-MFA/blob/eee5db5/docs/tv1-phase4.md).

## Accuracy and latency

The [comparison table](../results/tv4_phase4/accuracy_latency.csv) aligns each latency measurement with the **same seed-42 checkpoint** used for validation. It also lists the separate three-seed accuracy means and sample SD. The [figure](../results/tv4_phase4/accuracy_latency.pdf) shows seed-42 seen accuracy against latency at batches 1 and 64 for all seven checkpoints.

Timing is model forward only on an Intel Core Ultra 7 155H CPU with FP32, four Torch threads and fixed 224 × 224 inputs. Measurements use 8 warm-up passes, 20 timed passes per repeat and three repeats at batches 1 and 64. The CSV includes mean per-image latency, repeat SD per batch, parameter count and checkpoint SHA256. GPU latency and VRAM require a separate measurement on the shared GPU. See the [raw benchmark](../results/tv4_phase4/efficiency_cpu.csv).

| Model | Mean clean (%) | Mean seen (%) | Mean selection (%) | Batch 1 (ms/image) | Batch 64 (ms/image) |
|---|---:|---:|---:|---:|---:|
| B0 | 95.94 | 75.27 | 85.61 | 19.78 | 22.91 |
| B1 | 96.03 | 94.81 | 95.42 | 52.48 | 22.93 |
| B2 | 96.02 | 94.89 | **95.46** | 32.85 | 29.90 |
| A0 | 95.84 | 94.71 | 95.28 | 43.69 | 29.72 |
| A1 | 95.97 | 94.63 | 95.30 | 41.41 | 27.65 |
| A2 | 95.99 | 94.70 | 95.35 | 44.52 | 32.45 |
| P | 95.97 | 94.76 | 95.36 | 45.57 | 30.57 |

The laptop measurements vary with run order and machine conditions. B0, B1 and B2 share the same inference architecture and parameter count. Their first batch-one measurements range from 19.78 to 52.48 ms/image. In the reverse-order check they range from 40.54 to 44.50 ms/image, with B2 at 42.51 and P at 44.72 ms/image. Both orders give a lower batch-one point estimate for B2 than P, but the margin is unstable. The batch-64 difference between P and B2 is 0.67 ms/image, smaller than B2's within-run SD of 3.75 ms/image. Use these measurements as local timing evidence and base the choice on validation and architecture simplicity. See the [reverse-order check](../results/tv4_phase4/efficiency_cpu_batch1_reverse.csv).

## TV4 selection proposal

**Recommend B2 with λ = 1 for the accuracy/latency choice.** It leads the three-seed validation selection and seen accuracy. P trails B2 on both measures, so this is case C in the Go/No-Go rules in the assignment plan. P's mean clean deficit of 0.058 pp is within the 1.0 pp guardrail.

**Retain P unchanged as the research candidate**, with leave-one-out agreement, latent width 128, gate hidden width 128, λ = 1 and β = 0.25. Keep A2 at the same λ and β as the agreement control. This preserves the planned comparisons against B2 and A2 if the group elects to test the unseen hypothesis. TV1's recommendation to retain the design is compatible with treating B2 as the stronger validation choice. The unseen hypothesis will be decided on the held-out split after group approval.

The group still needs to record its choice, confirm the protocol and pin the suite fingerprint before final test evaluation. This report records the TV4 proposal. See the [review criteria](experiment_plan.md#pilot-and-ablation-review), [protocol](protocol.md#5-decision-rules) and [team decision log](decisions.md).

## Reproduce the measurements

Use the seed-42 weights from `molab/` in the team's checkpoint store and verify the SHA256 against each evaluation report. Run the benchmark on one machine with the same settings throughout.

```powershell
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
.\.venv\Scripts\python.exe scripts/benchmark_efficiency.py --runs runs/B0_seed42 runs/B1_seed42 runs/B2_seed42 runs/A0_seed42 runs/A1_seed42 runs/A2_seed42 runs/P_seed42 --device cpu --precision fp32 --batch-sizes 1 64 --warmup 8 --iterations 20 --repeats 3 --out .test_tmp/phase4_timing_rebuilt.csv
.\.venv\Scripts\python.exe scripts/aggregate_results.py --runs-dir runs --split val --efficiency .test_tmp/phase4_timing_rebuilt.csv --output-root .test_tmp/phase4_report_rebuilt
.\.venv\Scripts\python.exe scripts/benchmark_efficiency.py --runs runs/P_seed42 runs/A2_seed42 runs/B2_seed42 runs/B1_seed42 runs/B0_seed42 --device cpu --precision fp32 --batch-sizes 1 --warmup 8 --iterations 20 --repeats 3 --out .test_tmp/phase4_timing_reverse_rebuilt.csv
```

All 21 validation reports share one evaluation protocol. All seven timing checkpoint hashes match their seed-42 validation reports. The ablation deltas were recomputed from the source reports, and the artifact links and recorded source hashes were checked. The 16 focused tests in `tests/test_tv4_pipeline.py` and `tests/test_compare_evaluations.py` passed.
