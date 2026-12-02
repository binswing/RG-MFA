# TV4 phase 3: primary independent CPU validation

Status: completed and verified for the Phase-3 handoff.
Branch and commit title: `tv4/phase3-evaluation_and_analysis`.
Integration base: `d87ea60`.

## Primary evidence and ownership

The primary Phase-3 measurements are the user's independently executed CPU
validation runs from `.test_tmp/reeval_20261202_091821/`. All four checkpoint
inference runs completed on 2 December 2026. Every model scored 6,296 image IDs
on clean and nine seen conditions (62,960 predictions per model).

TV3 supplied and trained the checkpoints. TV4 independently ran evaluation,
verified outputs and produced comparison tables, figures and error analysis.
Original training configs, metadata and logs are attached after checkpoint SHA256
matching; they remain TV3 training evidence. Original CPU evaluation JSON, CSVs,
NPZ and checkpoint bytes were copied unchanged. `source_manifest.json` records
file ownership, source paths and hashes. Evaluation metadata still records CPU,
its actual software versions, timestamps and original source paths.

Canonical paths:

- Primary run artifacts: `runs/tv4_phase3_cpu/<Model>_seed42/`.
- Main report: `results/tv4_phase3/README.md` and `pilot_report.md`.
- Main tables: `results/tv4_phase3/tables/`.
- Error images and gate/severity diagnostics: `results/tv4_phase3/analysis/`.
- Exact provenance: `results/tv4_phase3/source_manifest.json`.
- TV3 reference: original `runs/<Model>_seed42/`, unchanged.

## Primary results (seed 42, suite v2, validation)

| Model | Clean Acc. (%) | Seen Acc. (%) | Clean Macro-F1 (%) | Seen Macro-F1 (%) |
|---|---:|---:|---:|---:|
| B0 | 95.7274 | 75.5241 | 95.6445 | 75.3646 |
| B1 | 95.9816 | 94.8468 | 95.9115 | 94.7498 |
| B2 | 96.2198 | 95.0392 | 96.1460 | 94.9372 |
| P | 95.8704 | 94.7815 | 95.8022 | 94.6830 |

Corrupted Accuracy is the equal mean over nine seen family/severity conditions.
Corrupted Macro-F1 averages their per-condition Macro-F1 over all 45 classes.
It is not F1 computed from a pooled confusion matrix. The pooled seen matrix
contains repeated evaluations of the same image IDs, not independent images.

B1 improves seen Accuracy over B0 by 19.3227 pp. B2 adds 0.1924 pp over B1.
B2 exceeds P by 0.2577 pp seen Accuracy and 0.3494 pp clean Accuracy. The pilot
does not demonstrate an advantage for P over B2. Single-seed validation cannot
establish statistical significance or a final research claim. No test or unseen
model accuracy is reported.

## Complete Phase-3 deliverables

- `pilot_report.md`: four-model comparison and initial error observations.
- `tables/pilot_comparison.csv`: primary scores, epochs, train fraction and deltas.
- `tables/common_confusions.csv`: top directed class errors for clean/seen.
- `tables/class_degradation.csv`: per-class F1/recall changes under corruption.
- `figures/`: primary Clean/Corrupted Accuracy and Macro-F1 charts (PNG/PDF).
- `runs/<model>/` inside the report: per-model severity/condition/class/count CSVs
  and clean/seen confusion heatmaps.
- `analysis/`: joint severity/family curves, P confusion and gate/agreement
  diagnostics, paired P/B2 error counts, class changes and `errors.pdf`.
  Example images are deterministically selected recovered, regressed and
  both-wrong cases from this CPU run, with actual prediction labels.
- `tables/tv3_reference_comparison.csv`: reference-only reproducibility check.
  Clean Accuracy agrees exactly; seen Accuracy differs by at most 0.003530 pp.
  Changed predictions over 62,960 cells: B0 21; B1 3; B2 3; P 3. CPU uses
  PyTorch 2.9.1+cpu versus the molab PyTorch 2.11.0 reference. Exact per-operation
  causes of those small differences are not asserted.
- `status.json`: ready, no missing artifacts. Attached original training records
  resolve the former packaging-only waiting status without changing evaluation.

## Reproduce the primary handoff

In the installed project environment, use fresh destination paths:

```powershell
cd "D:\BK\HK26\DL\RG-MFA"
.\.venv\Scripts\python.exe scripts/tv4_handoff.py --evaluation-root runs/tv4_phase3_cpu --training-root runs --runs-out .test_tmp/tv4_primary_rebuilt --out .test_tmp/tv4_report_rebuilt --data-root data/raw/NWPU-RESISC45
```

This command packages and verifies existing results; it does not train or run
new inference. It rejects checkpoint-mismatched training references and existing
destinations. It generates an exact-byte suite copy with the recorded Linux/Windows
line endings for corruption image rendering. The shared source YAML is unchanged.

To render only the primary tables/charts into a fresh directory:

```powershell
.\.venv\Scripts\python.exe scripts/pilot_report.py --runs-dir runs/tv4_phase3_cpu --seed 42 --out .test_tmp/tv4_primary_tables_rebuilt
```

## Binary artifacts and pre-push state

Checkpoints and prediction NPZ stay Git-ignored. A verified local archive of the
CPU predictions, evaluation JSON/CSVs, attached training records and manifest is
`.test_tmp/tv4_phase3_cpu_artifacts.zip` (weights excluded). Keep it with the
handoff: these CPU NPZ hashes differ slightly from TV3's GPU predictions and
must not be replaced by GPU archives. Restore matching weights from the molab
HF namespace by checkpoint SHA256 using the repository's storage instructions.
No binary artifact was uploaded in this preparation pass.

Small evaluation records and the main report are the
reviewable deliverables. The raw original reevaluation directory is preserved.
Earlier local drafts, TV3-first reports, the old incomplete snapshot and the
three-seed supplementary bundle are archived under `.test_tmp/tv4_phase3_history/`.
They are excluded from the proposed primary handoff; no group Git history or
TV3 run was removed. The full paper, design freeze and final test are later work.

## Verification

All checkpoint/NPZ hashes, image/class/condition axes and recomputed confusion
metrics were verified. Independent review confirmed all 20 copied primary
artifacts are byte-identical to the user's evaluation and that attribution is
preserved. Primary charts and error images are visually checked before handoff.
Final full-suite check: **203 passed, 1 skipped, 9 subtests passed** in 283.45 s.
The skipped module requires the optional `marimo` notebook dependency; it does
not cover TV4 validation/reporting. The test temporary directory was outside
the repo, with host visibility for Windows process tests. All 32 manifest file
hashes match; all 20 primary evaluation artifacts retain exact source bytes.
Charts now show numeric labels and a legend outside the data area.

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --tb=short --basetemp=D:\BK\HK26\DL\.test_tmp\tv4_primary_full_next
```

No new real training, inference or final test was started during packaging.
No dependency was added solely to make notebook checks run.
