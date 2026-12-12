# Building the LNCS paper

`main.tex` is the only entry point. The official Springer class and bibliography style ship with the source; their
provenance and checksums are in [THIRD_PARTY.md](THIRD_PARTY.md). Keep the class, the margins and the font sizes as
supplied.

The text is in `sections/`, the architecture figures are in `architecture/`. The result tables and figures are generated
from the 21 test reports, so the paper is compiled in a generated folder. From the repository root, with each run's
`predictions_test.npz` in `runs/<run>/` ([docs/tv3-phase5.md](../docs/tv3-phase5.md), "Rebuild"):

```sh
python scripts/aggregate_results.py --split test --efficiency results/tv4_phase4/efficiency_gpu.csv --output-root results/report_test
python scripts/make_figures.py --split test --model P --baseline B2 --data-root data/raw/NWPU-RESISC45 --efficiency results/tv4_phase4/efficiency_gpu.csv --out results/report_test/paper/figures
cd results/report_test/paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Without a local LaTeX installation, zip `results/report_test/paper/` and upload it to Overleaf (New Project → Upload
Project, compiler pdfLaTeX).

The numbers in the text are written by hand. `tests/test_paper.py` compares them with `results/test/` and checks the
labels, the references and the citations.

## Before submission

- Make the two repositories named in `sections/99_ai_disclosure.tex` public, or the links in the paper do not open.
- Confirm the AI disclosure (`sections/99_ai_disclosure.tex`) as a group.
- TV1: commit the source files of the three drawings in `architecture/`.
- TV1: check the description of MLF2Net_SAGM in `sections/02_related_work.tex` (notes from the full text in `docs/novelty_matrix.md`).
- Read the compiled pages: table widths, figure sizes, page breaks, references.
