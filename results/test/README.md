# Final test results

The 21 frozen runs (B0, B1, B2, A0, A1, A2, P at seeds 42, 123, 2026), each scored once on the test split on 11 December
2026. The reading, its limits and the commands are in [docs/tv3-phase5.md](../../docs/tv3-phase5.md).

| Path | Contents |
|---|---|
| `tables/` | `aggregate_results.py`: main results, ablation, every condition, severity, run index, timing |
| `stats/` | `stats.py`, unseen endpoint. `P_vs_B2.json` and `P_vs_A2.json` decide H1 and H3; the other pairs are exploratory |
| `analysis/` | `make_figures.py`: figures, paired errors, gate and agreement distributions |
| `seed_sensitivity.csv` | Exploratory: every comparison per seed, with intervals over images and over images and seeds |
| `agreement_check.csv` | The agreement check of protocol §5 |
