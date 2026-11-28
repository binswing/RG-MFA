# TV4 phase 2: checkpoint evaluation and automatic results

Branch and commit title: `tv4/phase2-evaluation`.
Integration base: `master` at `962a0b7`.

## Scope and acceptance

The team's phase-2 milestone is a trainable baseline and implemented model
modules. TV3 trains the original B0 and implements B1 corruption augmentation
and B2 consistency loss. Full B1/B2 training, the ablation matrix and final
held-out comparisons are not prerequisites for this milestone.

TV4 delivers clean/corrupted evaluation, confusion matrices, accuracy by
severity and automatic CSV results. The existing trained B0 validation record
satisfies the initial-baseline evidence; a tiny checkpoint integration test
verifies that the evaluator can actually score a checkpoint.

| Phase-2 requirement | Delivered implementation | Evidence |
|---|---|---|
| Score a checkpoint | `scripts/evaluate.py`, `rgmfa/engine/evaluator.py` | Random-weight ResNet-18 checkpoint inference on a tiny labelled image split; clean plus all nine seen conditions; checkpoint SHA256 recorded |
| Clean/corrupted metrics | `rgmfa/metrics.py`, evaluation JSON and CSV | Accuracy, Macro-F1 over the fixed class universe, per-class metrics, sample counts and selection score |
| Confusion matrix | `scripts/plots.py` | Raw count CSV for clean and each corrupted condition, pooled seen-count CSV, clean/seen row-normalized PNG and PDF heatmaps |
| Accuracy by severity | `scripts/plots.py` | Per-family L1/L2/L3 curves and equal-family mean Accuracy/Macro-F1 in `severity.csv` |
| Automatic result tables | `scripts/plots.py`, existing evaluator CSV export | Conditions, classes, severity and confusion-count tables, with source-report hash and original suite/checkpoint provenance |
| Reproducible B0 example | `results/phase2_b0_v1/` | Report generated from the existing real B0 JSON; no weights or paired NPZ are required for this rendering step |

## Existing trained B0 evidence

`runs/B0_seed42/` contains 25 training-log rows (epoch indices 0 through 24).
`meta.json` records 25 completed epochs and best epoch index 24. Its real
checkpoint-backed validation report records:

- Clean Accuracy: 96.1563%; clean Macro-F1: 96.0682%.
- Mean Accuracy over nine seen conditions: 69.7903%.
- Selection score: 0.8297331639.
- Suite version: **1**.
- Checkpoint SHA256:
  `2fa4d395fda49d47afc89dd00e7eecc74fde632fb429f3762805f2355fba0696`.

These are historical, single-seed validation measurements. The current shared
corruption YAML is v2; the generated example retains the v1 label and does not
combine the old B0 result with v2 calibration or future comparisons. The
checkpoint and paired prediction NPZ remain on TV3's machine. Rendering saved
counts is not a fresh checkpoint inference.

## Reproduce the phase-2 B0 tables and figures

Run from the repository root in the installed project environment:

```sh
python scripts/plots.py --run runs/B0_seed42 --out results/phase2_b0_v1_reproduced
```

This renders whatever `runs/B0_seed42/eval_val.json` holds at the time. The
committed example was rendered from the suite-v1 report. Once TV3 re-scores B0
under v2 (next section), the v1 report lives in `runs/B0_seed42/suite_v1/`, and
the v1 example is reproduced with `--run runs/B0_seed42/suite_v1`.

On the current Windows checkout, replace `python` with
`.\.venv\Scripts\python.exe`. Choose a fresh `--out` directory for each export;
existing output is preserved. The generated bundle contains:

```text
provenance.json
figures/confusion_clean.png and .pdf
figures/confusion_seen.png and .pdf
figures/severity.png and .pdf
tables/conditions.csv
tables/per_class.csv
tables/severity.csv
tables/confusion_clean.csv
tables/confusion_<family>_L1.csv, _L2.csv, _L3.csv
tables/confusion_seen.csv
```

CSV metric columns ending in `_pct` use percent. JSON summary values remain
fractions. Matrix rows are true classes and columns are predicted classes.
Heatmaps normalize each true-class row; an absent class is displayed as zero.
The pooled seen matrix sums nine evaluations of the same validation images;
it does not represent nine independent image datasets. Severity means give
equal weight to the three seen families.

## Which outputs feed the paper

`plots.py` renders one run's validation report for inspection; it is the
phase-2 deliverable named in the plan. The paper's tables and figures come only
from `scripts/aggregate_results.py` and `scripts/make_figures.py`. These read
all runs together, refuse runs scored under different protocols and average
over seeds. Both pipelines write files named `severity` and `confusion_seen`:
cite the aggregate outputs in the paper, never a single-run `plots.py` bundle.

## Score a checkpoint

TV3 supplies `best.pt` with its resolved `config` and `state_dict`. Keep the
committed data splits, install the pinned dependencies and run
`python scripts/verify_data.py` on the evaluation machine.

Score every run in the directory training wrote: `runs/<Model>_seed<N>/` for
the main matrix and `runs/<Model>_<variant>_seed<N>/` for variants such as the
lambda grid. Do not copy a checkpoint into a new name. A directory such as
`runs/B0_phase2_seed42/` is reported as variant `phase2` of B0 and never enters
the main tables. `scripts/run_matrix.py` already evaluates each trained run in place:

```sh
python scripts/evaluate.py --run runs/B1_seed42 --checkpoint best.pt --split val
python scripts/plots.py --run runs/B1_seed42 --out results/phase2_B1_seed42
```

**Re-scoring an existing run under a new suite version** (B0 under suite v2;
`docs/tv2-phase2.md` and the 2026-11-28 decision) also happens in place:

1. Move the four suite-v1 artifacts `eval_val.json`, `eval_val_conditions.csv`,
   `eval_val_per_class.csv` and `predictions_val.npz` into
   `runs/B0_seed42/suite_v1/`. The evaluator refuses to overwrite any of them.
   The reports read only `runs/*/eval_val.json`, so the subfolder keeps the
   history without entering any table.
2. Run `python scripts/evaluate.py --run runs/B0_seed42 --checkpoint best.pt --split val`.

Every run in one report must be scored under the same suite. The report refuses
main-matrix and variant runs whose suite, split, classes or conditions differ
from the main runs.

Use `--data-root` on evaluation if images are stored elsewhere, and
`--batch-size`/`--workers` to fit the machine. The evaluator
resolves the checkpoint's suite path against the current checkout unless
`--suite` is supplied. In this checkout the default path now contains v2,
even for the old B0 checkpoint. Use an archived suite explicitly if reproducing
v1 inference, and record which version was actually scored. Re-evaluating old
weights does not change the suite that originally selected their training epoch. Existing evaluation JSON,
CSVs, NPZ or lock files cause an error before checkpoint loading, protecting
the previous run. Complete clean/seen image coverage and class IDs are checked.

This handoff finishes TV4 phase-2 software and the saved-B0 report. It does not
start new training, select models on unseen corruptions, access the test split
or require the later comparison/ablation experiments.
