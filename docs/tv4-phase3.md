# TV4 phase 3: validation results and a CPU check of the evaluation

Validation split only: clean and the nine seen conditions. No test split, no unseen family and no design freeze.
Integration base: `d87ea60`.

## Validation results over three seeds

All seven models at seeds 42, 123 and 2026, from the evaluation files in `runs/<Model>_seed<N>/`. TV3 trained the
models and evaluated them on molab; their `predictions_val.npz` files are in `DL-261/rgmfa-runs` under `molab/`. The
outputs in `results/tv4_phase3/` come from the team's scripts: `aggregate_results.py` (`tables/`), `stats.py`
(`stats/`) and `make_figures.py` (`analysis/`). "Rebuild" below has the commands.

Mean ± sample SD over the three seeds, in %. Seen is the mean of the nine seen conditions, and selection is the mean of
clean and seen accuracy (protocol §4).

| Model | Selection | Clean Acc. | Seen Acc. | Clean Macro-F1 | Seen Macro-F1 |
|---|---|---|---|---|---|
| B0 | 85.61 ± 0.29 | 95.94 ± 0.23 | 75.27 ± 0.76 | 95.86 ± 0.24 | 75.11 ± 0.94 |
| B1 | 95.42 ± 0.02 | 96.03 ± 0.04 | 94.81 ± 0.05 | 95.96 ± 0.04 | 94.71 ± 0.04 |
| B2 | 95.46 ± 0.15 | 96.02 ± 0.17 | 94.89 ± 0.13 | 95.95 ± 0.17 | 94.79 ± 0.13 |
| A0 | 95.28 ± 0.09 | 95.84 ± 0.16 | 94.71 ± 0.01 | 95.77 ± 0.17 | 94.61 ± 0.02 |
| A1 | 95.30 ± 0.11 | 95.97 ± 0.07 | 94.63 ± 0.15 | 95.90 ± 0.09 | 94.53 ± 0.18 |
| A2 | 95.35 ± 0.12 | 95.99 ± 0.15 | 94.70 ± 0.09 | 95.92 ± 0.16 | 94.61 ± 0.10 |
| P | 95.36 ± 0.04 | 95.97 ± 0.09 | 94.76 ± 0.04 | 95.90 ± 0.09 | 94.67 ± 0.04 |

**Ablation** (`tables/ablation.csv`): the later model minus the earlier one, in pp, averaged over the three matched
seeds. A1c was not run.

| Step | Component | Δ clean | Δ seen | Δ selection |
|---|---|---|---|---|
| B0 → B1 | augmentation | +0.09 | +19.54 | +9.81 |
| B1 → B2 | consistency | −0.01 | +0.08 | +0.04 |
| B2 → A0 | matched projection | −0.18 | −0.18 | −0.18 |
| A0 → A1 | multi scale | +0.12 | −0.08 | +0.02 |
| B2 → A1 | multi scale with projection | −0.06 | −0.26 | −0.16 |
| A1 → A1c | concat control | not run | | |
| A1 → A2 | learned gate | +0.03 | +0.07 | +0.05 |
| A2 → P | agreement | −0.03 | +0.05 | +0.01 |
| B2 → P | full method | −0.06 | −0.13 | −0.10 |

**Paired bootstrap on the seen endpoint** (`stats/`): image IDs resampled jointly over the three seeds, 10,000
resamples, bootstrap seed 2026.

| Comparison | Δ seen (pp) | 95 % interval | Δ clean (pp) |
|---|---|---|---|
| P vs B2 | −0.13 | −0.31 to +0.04 | −0.06 |
| P vs A2 | +0.05 | −0.11 to +0.21 | −0.03 |
| A2 vs B2 | −0.19 | −0.36 to −0.01 | −0.03 |

- H1 (P > B2) and H3 (P > A2) are defined on the unseen endpoint of the test split (protocol §3 and §5), so they are
  decided only after the design freeze. On the seen endpoint, the only one available on validation, neither comparison
  meets the §5 rule (mean difference above 0 and a 95 % interval that excludes 0). P is 0.13 pp below B2 and level
  with A2. A2 is below B2, and its interval excludes 0.
- Guardrail H4 is also read on the test split. On validation, P's clean accuracy is 0.06 pp below B2's, well within
  the 1.0 pp limit.
- Augmentation (B0 → B1) is the only large step. Every other step is below the 0.5 pp noise floor of §5.
- The ablation review and the design freeze are for the team (experiment plan, "Pilot and ablation review"); nothing
  is recorded in `docs/decisions.md`.

**Analysis** (`analysis/`, P against B2): severity and family curves for all seven models, P's seen confusion matrix
and its gate and agreement distributions over the three seeds, paired outcome counts per seed and condition
(`error_counts.csv`), per-class F1 changes over the three seeds (`per_class_change.csv`), and recovered, regressed and
both-wrong examples from seed 42 with their images (`errors.pdf`, `error_examples.csv`). The examples are picked
deterministically. They show what errors look like, not why they happen.

## CPU check of the seed-42 evaluation

TV4 ran `scripts/evaluate.py` again, on CPU, for TV3's B0, B1, B2 and P checkpoints of seed 42 (2 December 2026;
Python 3.12.8, torch 2.9.1+cpu; code at `d87ea60` with uncommitted local changes, so `code_dirty` is true). Against
TV3's molab evaluation of the same checkpoints (`results/tv4_phase3/cpu_check/tv3_reference_comparison.csv`):

| Model | Δ clean (pp) | Δ seen (pp) | Predictions that differ |
|---|---|---|---|
| B0 | 0.0000 | −0.0035 | 21 of 62960 |
| B1 | 0.0000 | −0.0035 | 3 of 62960 |
| B2 | 0.0000 | −0.0018 | 3 of 62960 |
| P | 0.0000 | +0.0018 | 3 of 62960 |

The evaluation therefore reproduces on another machine and software stack, apart from 3 to 21 predictions in 62,960.
The results above use TV3's evaluation files, which cover all 21 runs and were made at clean commits; the CPU files
check them and do not replace them.

- `runs/tv4_phase3_cpu/<Model>_seed42/` holds the CPU evaluation JSON and CSV files, plus TV3's `config.yaml`,
  `meta.json` and `log.csv`, copied after the checkpoint sha256 matched. The CPU evaluation ran without them, so its
  metadata has no hashes for `config.yaml` and `meta.json`. `source_manifest.json` (there and in
  `results/tv4_phase3/cpu_check/`), written when TV4 packaged the files (commit `b874729`), records where each file
  came from, with its sha256. `aggregate_results.py` reads only `runs/<run>/`, so these files do not enter the
  tables.
- The CPU `predictions_val.npz` files are only in TV4's local archive, not in `DL-261/rgmfa-runs` (the checkpoints
  are TV3's, already there). The clean and seen differences can be checked from the committed JSON files; the counts of
  differing predictions need the CPU npz files. Uploading them to `DL-261/rgmfa-runs` under a prefix of their own (for
  example `tv4_cpu/<run>/`) would make that check possible for everyone.
- `python scripts/compare_evaluations.py --runs-dir runs/tv4_phase3_cpu --reference runs --out <new file>.csv`
  recomputes the comparison: the clean and seen differences from the committed files, and the prediction counts when
  the CPU npz files are in place. `tests/test_compare_evaluations.py` checks that the committed differences follow
  from the committed evaluation files.

## Rebuild

From the repository root, with each run's `predictions_val.npz` in `runs/<run>/` (download them from
`DL-261/rgmfa-runs` as in the README, "Checkpoint storage"), and with the images in `data/raw/NWPU-RESISC45` for
`errors.pdf`. Each output folder must not exist yet. The validation runs were evaluated before the suite file's
fingerprint was filled in (commit `879eea4`), which changed the file's hash but none of its corruption levels, so
`errors.pdf` needs the earlier file (first line below; run it in Git Bash, because PowerShell's `>` re-encodes it).

```sh
git show 50ef2d1:configs/corruptions/eval_suite.yaml > eval_suite_val.yaml
python scripts/aggregate_results.py --split val --runs-dir runs --output-root <new folder>
python scripts/stats.py --a P --b B2 --split val --runs-dir runs --out P_vs_B2.json
python scripts/stats.py --a P --b A2 --split val --runs-dir runs --out P_vs_A2.json
python scripts/stats.py --a A2 --b B2 --split val --runs-dir runs --out A2_vs_B2.json
python scripts/make_figures.py --runs-dir runs --split val --out <new folder> --model P --baseline B2 --data-root data/raw/NWPU-RESISC45 --suite eval_suite_val.yaml
```

`tables/` is the `tables/` folder of the first command's output.

## Next

- The team's ablation review and the design freeze, recorded in `docs/decisions.md` by the team.
- Then the single test evaluation (protocol §6), which also decides H1 to H4.
