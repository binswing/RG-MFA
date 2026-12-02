# TV4 phase-3 validation pilot

Status: **ready**. Seed: 42.

| Model | Status | Clean Acc. (%) | Corrupted seen Acc. (%) | Clean Macro-F1 (%) | Seen Macro-F1 (%) |
|---|---|---:|---:|---:|---:|
| B0 | available | 95.7274 | 75.5241 | 95.6445 | 75.3646 |
| B1 | available | 95.9816 | 94.8468 | 95.9115 | 94.7498 |
| B2 | available | 96.2198 | 95.0392 | 96.1460 | 94.9372 |
| P | available | 95.8704 | 94.7815 | 95.8022 | 94.6830 |

Corrupted denotes seen conditions only. Pending cells are not zero scores.

## Common observed errors

- B0, clean: palace -> church, 17 errors (12.59% of true-class evaluations).
- B0, seen: golf_course -> meadow, 348 errors (21.72% of true-class evaluations).
- B1, clean: palace -> church, 20 errors (14.81% of true-class evaluations).
- B1, seen: palace -> church, 158 errors (13.00% of true-class evaluations).
- B2, clean: palace -> church, 14 errors (10.37% of true-class evaluations).
- B2, seen: palace -> church, 132 errors (10.86% of true-class evaluations).
- P, clean: palace -> church, 16 errors (11.85% of true-class evaluations).
- P, seen: palace -> church, 152 errors (12.51% of true-class evaluations).

## Interpretation limits

- Single seed: no between-seed SD or final superiority claim
- Seen confusion counts repeat the same images across nine conditions
- Image-specific/paired error analysis requires the verified prediction NPZ
- The v2 seen levels were calibrated on an earlier B0 checkpoint; these are seen-validation comparisons

These count-based observations do not establish the visual cause of an error.
