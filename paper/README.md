# Building the LNCS paper

The official Springer class and bibliography style ship with the source. Their
provenance and checksums are in [THIRD_PARTY.md](THIRD_PARTY.md).
Keep the class, margins and font sizes as supplied.

Compile `member4.tex` for the evaluation-only draft, or `main.tex` to integrate
all four members' sections. For measured results, first run
the evaluation, aggregation and figure commands in the [project README](../README.md),
then compile the generated paper directory under `results/report_val/` or
`results/report_test/`. Each generated directory includes the sections, references,
tables and available figures. Share that directory with the other authors or zip
its contents for Overleaf. Choose `main.tex` and pdfLaTeX. Local commands:

```sh
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The source uses the audited split counts and the committed corruption calibration.
To regenerate the calibration plot from TV2's CSV, run
`python scripts/make_figures.py --calibration --out <fresh-path.pdf>` from the repository root.
The abstract and results distinguish these measurements from classifier performance.
Review paired statistics and illustrative errors before writing causal explanations.
TV1 owns the introduction, related work and method. TV2 and TV3 own dataset and
training setup. Before submission, integrate their sections, author names, final
results and disclosure. Inspect the compiled pages, table widths, citations and
figure labels. Submit the final PDF with the code and checkpoint access instructions.
