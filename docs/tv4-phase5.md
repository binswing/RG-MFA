# TV4 phase 5: the paper

- **Date:** 10 December 2026 (TV4); reviewed and rewritten by TV3 on 11 December, after the test.
- **Test results:** [tv3-phase5.md](tv3-phase5.md) and [results/test/](../results/test/README.md). **Building the paper:** [paper/README.md](../paper/README.md).

TV4 integrated TV1's introduction, related work and method with a setup section based on TV2's and TV3's records, and wrote the metrics, the discussion and a validation version of the results. That version was finished before the design freeze. The review changed:

| Part | Change |
|---|---|
| Abstract, results, conclusion | Test results instead of validation, with P as the proposed method. Every verdict stands next to its limits: the seeds, haze, B1 and B0 |
| Metrics | The frozen decision rules, including the agreement threshold and its change before the test |
| Setup | A data table and a suite table with the severities of all levels ([tv2-phase4.md](tv2-phase4.md)), the training ranges and the choice of λ |
| Cost | GPU timings ([tv4-phase4.md](tv4-phase4.md)) instead of the first CPU timings |
| Introduction, method | Expected effects of corruptions on the layers are no longer stated as facts; A1c is removed because it was never trained |
| Related work | Cites MLF2Net_SAGM, an earlier gated multilayer fusion for remote sensing |
| AI disclosure | Names Claude, which had been missing |
| Figures | The family chart shows points with the range over the seeds; its legend no longer covers data |
| Files | One paper (`main.tex`). The validation and evaluation-only versions and the checkpoint inventory from before the freeze are removed; they are in commit `47da973` |

What is left before submission is listed in [paper/README.md](../paper/README.md).
