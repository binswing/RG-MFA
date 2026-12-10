# TV4 Phase 4 results

Validation only. The reading and the commands are in [docs/tv4-phase4.md](../../docs/tv4-phase4.md).

| File | Contents |
|---|---|
| [efficiency_gpu.csv](efficiency_gpu.csv), [efficiency_gpu_repeat.csv](efficiency_gpu_repeat.csv) | Forward time, parameters and peak memory of the seven seed-42 checkpoints on one RTX 2050, measured twice (`benchmark_efficiency.py`) |
| [lambda_grid.csv](lambda_grid.csv) | B2 at seed 42 with λ = 1, 4 and 12 |
| [P_vs_A1.json](P_vs_A1.json) | Paired bootstrap of P against A1 on the seen endpoint (`stats.py`) |

The ablation table and the other paired comparisons are in [../tv4_phase3/](../tv4_phase3/README.md).
