# TV4 phase 3: validation outputs

Seven models (B0, B1, B2, A0, A1, A2, P), seeds 42, 123 and 2026, clean and seen validation conditions, built from
`runs/<Model>_seed<N>/` on master at `d87ea60`. Commands and reading: `docs/tv4-phase3.md`.

- `tables/`: `aggregate_results.py` (main results, run index, ablation, conditions, severity, variant runs).
- `stats/`: `stats.py`, paired bootstrap on the seen endpoint (P vs B2, P vs A2, A2 vs B2).
- `analysis/`: `make_figures.py`, P against B2.
- `cpu_check/`: TV4's CPU evaluation of the seed-42 B0, B1, B2 and P checkpoints compared with TV3's evaluation, and
  the manifest of the CPU files in `runs/tv4_phase3_cpu/`.

No test or unseen results.
