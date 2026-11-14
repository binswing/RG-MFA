# TV4 phase 1 verification

Date: 14 November 2026. Base: `origin/master`, commit `9b3be14`. Working branch: `tv4-phase1`. This records software checks; it does not certify dataset/model training or the research hypothesis.

## Commands and observed results

Focused checks:

```powershell
python -m pytest tests/test_metrics.py tests/test_metrics_extended.py tests/test_evaluator.py tests/test_evaluation_templates.py -q --tb=short --basetemp=.test_tmp/tv4-final
```

**29 passed, 9 subtests passed.** This includes the repository's original three metric tests. Checks cover hand-calculated confusion/Accuracy/Macro-F1, fixed 45-class averaging and zero division, scikit-learn agreement, invalid labels, sample seed SD, complete/partial scopes, paired IDs and manifests, unseen/test freeze guards, clean/seen selection weighting, CPU inference, nonfinite/wrong-width logits, optional gate output, preservation of frozen child BatchNorm modes, JSON/CSV/NPZ serialization, command-line execution and template overwrite protection.

Manual smoke command, with all artificial inputs and no downloaded weights:

```powershell
python scripts/evaluate.py --run .test_tmp/verified_smoke --predictions examples/tv4/predictions.csv --classes examples/tv4/classes.txt --manifest examples/tv4/val.txt --allow-partial --data-kind synthetic_smoke
```

Succeeded; output identifies `scope=clean_and_seen`, `suite_complete=false`, `data_kind=synthetic_smoke` and `checkpoint_inference=false`. The sample's Accuracy is 100% on clean and 50% on the single noise condition; these are fixture checks, **not model results**. Incomplete-scope selection/overall/unseen metrics are undefined. Generated smoke outputs are local under the ignored `.test_tmp/`, not research tables.

Full repository check:

```powershell
python -m pytest -q --tb=no --basetemp=.test_tmp/full-suite-final
```

**33 failed, 30 passed, 2 skipped, 9 subtests passed.** Before the TV4 changes the same integration base had **36 failed, 1 passed, 2 skipped**. TV4's three original failures are resolved. The remaining 33 are the same pre-existing `NotImplementedError` failures outside TV4:

| File | Failing test names / parameter cases | Count |
|---|---|---:|
| `test_corruptions.py` | `test_shape_dtype_and_change` for gaussian_noise, gaussian_blur, jpeg, motion_blur, haze; `test_same_key_same_output` for the same five; `test_input_not_modified_in_place`; `test_severity_is_monotonic` for gaussian_noise, gaussian_blur, jpeg, haze | 15 |
| `test_dataset.py` | `test_stratified_fraction_is_seeded_balanced_and_nested` | 1 |
| `test_losses.py` | `test_js_zero_for_identical_predictions`; `test_js_nonnegative_bounded_symmetric`; `test_js_finite_for_extreme_and_half_precision_logits`; `test_lambda_zero_equals_ce` | 4 |
| `test_models.py` | `test_logits_shape` for all six FUSIONS; `test_gates_on_simplex` for gate/agreement_gate; `test_gradients_reach_fusion_and_backbone` for uniform/concat/gate/agreement_gate; `test_agreement_leave_one_out` | 13 |

The two skipped tests are `test_split_sizes_and_disjoint` and `test_45_classes_700_each`, because real split files do not exist on the integration base. Tests are not suppressed or marked passing to hide unfinished modules; the existing full CI is therefore still expected to fail until TV1/TV2/TV3 implementations are integrated. The separate remote TV3 phase-1 branch has not been merged or cherry-picked here.

The Windows sandbox could not write the default external pytest temp root; using the ignored repo-local `--basetemp` resolved that environment issue. It did not require changing assertions or ignoring test failures.

## Paper and template checks

- Generated five empty CSV templates and four LNCS result tables using `--init-templates`.
- Checked all TeX begin/end environments, included source paths, duplicate labels and label references statically.
- Compared bundled Springer class/style SHA256 against the official archive; exact hashes are in `paper/THIRD_PARTY.md`. `.gitattributes` prevents vendor line-ending conversion.
- Authored files pass `git diff --check`. Unmodified upstream `vendor_history.txt` retains its original trailing whitespace/final blank line so the bundled vendor resources remain byte-for-byte copies; this is not an authored-code formatting defect.
- A read-only independent reviewer found no Critical/Important defect in the phase-1 implementation. The unused alternate severity-schema helper was removed; selection-weight coverage and preservation of mixed child modes were added after review.

## Limitations and remaining checks

There is no TeX engine (`pdflatex`, `latexmk` or `tectonic`) in this environment. **The paper has not been compiled or visually inspected as a PDF.** Follow `paper/README.md` on Overleaf/TeX. Static checks do not prove table widths or pagination.

No actual dataset, corruption fingerprint, trained checkpoint, automatic model/dataset assembly, measured experiment aggregation, plots, bootstrap statistics or efficiency benchmark has been validated. The CSV CLI and supplied-model adapter are functional phase-1 boundaries; downstream research modules still need integration. The design freeze is not declared by this branch.

Observed environment: Windows, Python 3.12.8, NumPy 2.4.2, PyTorch 2.9.1, scikit-learn 1.9.1. Model adapter tests ran on CPU. The group's final CUDA/PyTorch lock and actual hardware records remain TV3's responsibility.
