# TV4 Phase 4 results

The analysis compares clean and nine seen validation conditions from 21 molab runs. Accuracy uses seeds 42, 123 and 2026. CPU timings use the exact seed-42 checkpoints, with SHA256 matched to the corresponding validation reports.

| File | Contents |
|---|---|
| [ablation.csv](ablation.csv) | Matched-seed component deltas |
| [lambda_grid.csv](lambda_grid.csv) | B2 seed-42 comparison of λ = 1, 4 and 12 |
| [accuracy_latency.csv](accuracy_latency.csv) | Same-checkpoint seed-42 accuracy and latency plus separate three-seed accuracy statistics |
| [accuracy_latency.pdf](accuracy_latency.pdf) | Seed-42 seen accuracy against CPU latency, with horizontal bars showing SD across repeat means |
| [efficiency_cpu.csv](efficiency_cpu.csv) | Checkpoint hashes, settings and raw timing summaries for batches 1 and 64 |
| [efficiency_cpu_batch1_reverse.csv](efficiency_cpu_batch1_reverse.csv) | Run-order sensitivity check at batch 1 |
| [provenance.json](provenance.json) | Accuracy and ablation source hashes |

TV4 proposes **B2 with λ = 1** for the validation and efficiency choice. Retain P as the candidate and A2 as the agreement control for the planned unseen comparison if the group approves the freeze. CPU timing varies with machine conditions, as the reverse-order check shows. The [handoff and decision rationale](../../docs/tv4-phase4.md) explain the measurements and interpretation.
