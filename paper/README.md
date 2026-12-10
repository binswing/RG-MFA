# Building the LNCS paper

The official Springer class and bibliography style ship with the source. Their
provenance and checksums are in [THIRD_PARTY.md](THIRD_PARTY.md).
Keep the class, margins and font sizes as supplied.

Compile `member4.tex` for the evaluation-only draft. Use `validation_review.tex`
within the measured validation report and `main.tex` within the final test report.
For measured results, first run
the evaluation, aggregation and figure commands in the [project README](../README.md),
then compile the generated paper directory under `results/report_val/` or
`results/report_test/`. Each generated directory includes the sections, references,
tables and available figures. Share that directory with the other authors or zip
its contents for Overleaf. Choose the matching entry point and pdfLaTeX.
Local commands for the test report:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Rebuild the validation review

The [review PDF](validation_review.pdf) uses the 21 molab validation reports
and predictions described in the [Phase 3 handoff](../docs/tv4-phase3.md), with
the [Phase 4 CPU measurements](../results/tv4_phase4/README.md).
Use a fresh report directory and the original suite file for rendering the
matched error images. The later fingerprint pin preserves the parameters but
changes the YAML file hash stored in the earlier validation reports.

```sh
git show 50ef2d1:configs/corruptions/eval_suite.yaml > validation_suite.yaml
python scripts/aggregate_results.py --runs-dir runs --split val --efficiency results/tv4_phase4/efficiency_cpu.csv --output-root results/report_val
python scripts/make_figures.py --runs-dir runs --split val --model P --baseline B2 --suite validation_suite.yaml --data-root data/raw/NWPU-RESISC45 --efficiency results/tv4_phase4/efficiency_cpu.csv --out results/report_val/paper/figures
cd results/report_val/paper
pdflatex -interaction=nonstopmode -halt-on-error validation_review.tex
bibtex validation_review
pdflatex -interaction=nonstopmode -halt-on-error validation_review.tex
pdflatex -interaction=nonstopmode -halt-on-error validation_review.tex
```

The source uses the audited split counts and the committed corruption calibration.
To regenerate the calibration plot from TV2's CSV, run
`python scripts/make_figures.py --calibration --out <fresh-path.pdf>` from the repository root.
The abstract and results distinguish these measurements from classifier performance.
Review paired statistics and illustrative errors before writing causal explanations.
TV1's introduction, related work and method are integrated, along with a
setup section based on TV2 and TV3's protocol and run records. Before
submission, confirm the setup text, author names and disclosure with the team,
integrate the approved test results, and inspect the compiled pages, table
widths, citations and figure labels.
