# Member 4 verification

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
