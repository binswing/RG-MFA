# Member 4 verification

## Phase-2 verification on 28 November 2026

Integration base: `master` at `962a0b7`. This handoff is restricted to TV4's
phase-2 requirements in `docs/tv4-phase2.md`; the earlier cross-member training
handoff has been replaced. B0's first validation result is already available.
Full B1/B2 training is not required to accept TV4 phase 2.

| Check | Result |
|---|---|
| Full repository tests | **140 passed, 9 subtests passed**, no skips |
| Checkpoint integration | A saved random-weight ResNet-18 scored clean plus nine seen conditions on a tiny synthetic image split; checkpoint hash, metrics, paired predictions and the phase-2 plot/table bundle were checked |
| New plots/export regression tests | Eight pass: real saved B0 export without weights/NPZ, analytically known counts and severity values, PNG/PDF output, overwrite protection, inherited Windows read permissions and invalid/out-of-scope report rejection |
| Evaluation handoff | Existing JSON/CSV/NPZ/lock artifacts fail before checkpoint loading; evaluator uses training's shared code-dirty rule |
| B0 acceptance evidence | 25 log rows, 25 completed epochs, real checkpoint-backed validation report under suite v1 |
| Generated phase-2 example | `results/phase2_b0_v1/`: source hash, original checkpoint provenance, three PNG/PDF figures and automatic metric/confusion CSVs |
| Data verification | All 31,500 images passed `scripts/verify_data.py`; train 18,900, validation 6,296, test 6,298, six exclusions |
| Corruption table | `scripts/corruption_table.py --check` passes for suite v2 |

Tests ran in the isolated Windows `.venv` with Python 3.12.8, PyTorch 2.9.1+cpu,
TorchVision 0.24.1+cpu, NumPy 2.5.5, Pillow 13.0.0 and OpenCV 5.0.0.93.

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
.\.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp=.test_tmp/tv4-phase2-publish-checked
.\.venv\Scripts\python.exe scripts/plots.py --run runs/B0_seed42 --out results/phase2_b0_v1_reproduced
.\.venv\Scripts\python.exe scripts/verify_data.py
.\.venv\Scripts\python.exe scripts/corruption_table.py --check
```

Suite-v2 fingerprint:
`43fa43b7767436f15de96bd8454934173a42c57ca9e1068370ff588bacdcd332`.
Manifest SHA256:
`8623eb0073ba0a5084d6d51ea51853bc3a0d873582343e954718b165505da31e`.

The generated B0 example renders the saved **v1** JSON; it does not run fresh
inference, access test images or assert a v2 result. TV3 keeps the real weights
and paired prediction NPZ separately. The synthetic checkpoint test proves
software integration and is not reported as a trained-model measurement.
Independent review found no important defect. It checked all 10 condition
rows, 450 per-class rows, 11 confusion-count CSVs, recomputed Macro-F1 and the
source/provenance hashes against the original B0 JSON. The severity curve and
both 45-class heatmaps were visually inspected: axes, class labels, legends
and the suite-v1 title are readable. No new real training is part of this handoff.


## Historical verification on 18 November 2026

Local verification on 18 November 2026 used the integrated GitHub master at
`cc89740`, Python 3.12 and CPU PyTorch 2.9.1. The root README lists the commands
for reproducing the checks and for evaluating future trained checkpoints.

| Check | Outcome |
|---|---|
| TV4 metrics, evaluator, templates and reporting | 36 tests and 9 subtests passed |
| Checkpoint integration | A random-weight ResNet-18 checkpoint ran inference on clean and all nine seen conditions of a tiny synthetic validation split. The evaluator checked IDs, labels and the paired output digest. |
| Timing | CPU forward timing on a saved checkpoint, including parameter count, completed. GPU timing needs the benchmark machine. |
| Reporting | Known paired predictions exercised the val/test report paths, matched-seed differences, bootstrap interval, class and gate summaries and PDF figures. A changed prediction archive failed the digest check. |
| Paper | Tectonic 0.17 compiled the LNCS review PDF with its three cited references and the measured calibration figure. All three draft pages were inspected. The validation and test paper bundles also compiled using temporary software fixtures. |
| Full repository suite | 87 passed, 16 failed, 1 skipped, plus 9 passing subtests. Four loss tests and twelve multiscale/fusion tests reach existing TV3/TV1 placeholders. The skipped dataset test needs the original images. |

The audit and calibration measurements in the draft come from
`results/tables/dataset_audit.md` and `results/tables/corruption_calibration.csv`.
The checkpoint and comparison tests used artificial fixtures in temporary directories.
No trained checkpoint, validation result, final test result or GPU efficiency comparison
was available at handoff. The group must add the selected checkpoints, review the
validation comparisons and freeze the design before scoring the held-out suite.
