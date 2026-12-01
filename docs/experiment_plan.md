# Evaluation and reporting plan

Integration base: `origin/master` (`cc89740`), 18 November 2026. Evaluation and reporting are implemented. Trained-model measurements are pending.

## Protocol authority and differences from the initial Word plan

The supplied assignment and Word allocation define the task. The group repository contains later proposed protocol choices in `docs/protocol.md` and `configs/base.yaml`. This handoff preserves those choices so member branches share one experiment definition:

| Item | Current repository choice |
|---|---|
| Primary endpoint, proposed | Unseen-family mean Top-1 Accuracy |
| Secondary endpoints | Overall/seen means, clean Accuracy, clean/corrupted Macro-F1, worst condition, drop |
| Checkpoint selection | `(clean val Accuracy + mean seen val Accuracy) / 2` |
| Before design freeze | Clean and seen validation only; no unseen evaluation on any split |
| JS coefficient selection | B2 seed 42, grid {1,4,12}; reuse chosen coefficient for fusion variants |
| Training schedule | 25 fixed epochs, cosine schedule; no early stopping in shared base config |
| Agreement reference | Leave-one-out, as set in shared model config; TV1 owns method implementation |
| Additional controls | A0 matched layer4 projection, A1c concatenation, X AugMix if feasible |

These differ from the early Word draft (overall primary, a different lambda grid, optional early stopping and mean-including-self agreement). They remain **proposals requiring group review before results**, not changes independently validated by TV4. This branch does not silently change the shared endpoint or claim that design freeze has happened.

The later Word schedule targets internal completion on 30 November; the assignment submission deadline remains 13 December 2026. First complete the phase-1 integration, then use the 20/11 review and 24/11 design freeze as internal targets if the group retains the shortened schedule. Do not mark old milestones complete merely because their dates have passed.

## Questions and experiment matrix

| Comparison | Question / isolated factor | Priority |
|---|---|---|
| B0 → B1 | Does seen corruption augmentation help? | Core |
| B1 → B2 | Does JS consistency help beyond augmentation? | Core |
| B2 → A0 | Does an equally sized projection head explain the gain? | Added control |
| A0 → A1 | Does multi-scale information help with projection capacity controlled? | Added control |
| A1 → A1c | Does concatenation compete with weighted aggregation? | Added control |
| A1 → A2 | Are learned weights better than uniform weights? | Core |
| A2 → P | Does the agreement signal itself help? | Core |
| B2 → P | Does the complete proposal beat the robust baseline? | Core |
| X versus B2/P | Comparison with the actual AugMix recipe under declared compute budgets | Optional |

B0 uses clean training; B1 uses seen corrupted views without JS; B2 uses the same view policy plus JS. A1/A2/P share projected multi-scale features and robust training, changing only the fusion mechanism. The model implementation must match `configs/experiments/*.yaml` before any claims are made. Do not call B2 AugMix.

First run the six core variants B0/B1/B2/A1/A2/P at seed 42 on validation. Prioritize seeds 42,123,2026 for B2/A2/P: 12 core training runs if seed-42 configs remain unchanged. A0, A1c and X add three optional seed-42 runs. After job 03, B0, B1, A1 and A0 were also trained with seeds 123 and 2026 (molab job 04, 01/12), because their seed-42 steps were no larger than the spread between seeds; all seven models now have three seeds (`docs/tv3-phase3.md`). `experiments/index.csv` is the run registry: planned/optional status, plus score and provenance columns that TV3 copies from the run's `eval_val.json` once the run is trained and evaluated. Report tables are always regenerated from `runs/*/eval_*.json`, never from this file. A changed configuration gets a new run ID and cannot reuse an incompatible pilot as a final run.

Use the same split, pretrained weights, preprocessing, optimizer/scheduler policy, effective batch size and evaluation instances. Record steps, views per step, actual runtime/GPU-hours, tuning budget and epochs. Two-view training has extra compute even with the same epoch count. Keep negative results, aborted runs and changes of hypothesis visible.

## Data and corruption protocol

RESISC45 (audited by TV2, `results/tables/dataset_audit.md`): 31,500 RGB images, 45 classes, 700/class. The TorchGeo lists (18,900/6,300/6,300) minus 6 cross-split duplicates (`data/splits/exclusions.csv`) give **18,900/6,296/6,298**; read the counts from the split lists rather than hardcoding them. `data/splits/classes.txt` is authoritative for class ID order. Each split file contains one `class/image.jpg` per line. Do not hardcode a new class order in the evaluator.

TV2 must confirm access/license, duplicate/near-duplicate policy, label mapping, split SHA256 and preprocessing. If duplicates are excluded according to a rule fixed before testing, the actual evaluation manifest changes and the removed count must be reported. For real data the evaluator checks exact IDs/labels against the split list (default `data/splits/<split>.txt`, required for val and test alike); it does not assume a hardcoded count after exclusions.

The YAML currently contains suite **v2** (2026-11-27). The seen levels were recalibrated so that each costs B0 about 5 / 20 / 40 pp of val accuracy. The unseen levels
match the seen families' mean SSIM at each level, with no model involved.
The full parameter table, with implementation, library versions and calibration evidence, is generated in `results/tables/corruption_parameters.md`:

| Family | Group | L1 | L2 | L3 |
|---|---|---|---|---|
| gaussian_noise | seen | sigma .02 | .035 | .05 |
| gaussian_blur | seen | sigma .9 | 1.5 | 2.3 |
| jpeg | seen | quality 25 | 14 | 9 |
| motion_blur | unseen | kernel 5 | 8 | 11 |
| haze | unseen | opacity .26 | .41 | .55 |

Software indices are 0,1,2; clean=-1. Corruption applies after resize to 224 and before ImageNet normalization. Evaluation seed 2026 is separate from training seeds; identical image ID/family/level must produce the same corrupted input across all models and training seeds. Keep JPEG encoder, blur kernel/padding, motion angle, haze color/formula and package versions in the corruption specification. Training uses the seen-only continuous ranges in `train_seen.yaml`.

Clean + nine seen validation conditions require 62,960 forward evaluations (6,296 × 10) on the full validation split; clean + all fifteen corrupted conditions require 100,768 (6,298 × 16) on the test split per training seed. No third unseen family is added (TV2 decision, 2026-11-27): the unseen set stays motion blur + uniform haze, as in the plan.

## Checkpoint handoff and evaluation

TV3 provides one directory per row of `experiments/index.csv`. Include the validation-selected
`best.pt` with a strict model `state_dict` and resolved training `config` (model name, model
settings, data and evaluation settings), plus config.yaml, training log, metadata, checkpoint
SHA-256 and hardware time. Use the committed class order. TV1's fusion model must be
available through `rgmfa.models.build_model` for each multiscale run.
The small files are committed. `best.pt` and `predictions_<split>.npz` go to the private Hugging Face repo
`DL-261/rgmfa-runs` under the same run path (README, Checkpoint storage), and the repo is tagged at the design freeze.
Start with B0, B1, B2 and P at seed 42, then include A1 and A2 for ablation. If resources allow,
repeat B2, A2 and P with seeds 123 and 2026. Register missing/failed runs with a reason.

Run directories are named after the config's `name`: `<Model>_seed<N>` for the main matrix
(`X_seed42` for the AugMix baseline). Variants of a model are `<Model>_<variant>_seed<N>`, for
example the λ grid `B2_lam1_seed42`, `B2_lam4_seed42` and `B2_lam12_seed42`, a data-fraction run
`P_frac25_seed42`, or the laptop pilots `B0_laptop_seed42` … `P_laptop_seed42`. The report generator lists
variants in `tables/variant_runs.csv` and keeps them out of the main tables, statistics and
figures. Any other directory name holding an evaluation is an error. λ = 1 was chosen on 01/12
(decisions.md): it is set in the B2/A0–P configs, the λ = 4 run (trained as `B2_seed42` while 4 was
the config default) was renamed `B2_lam4_seed42`, and a new `B2_seed42` was trained at λ = 1. molab job 02
trained A1, A2 and P on the code from before that change; they are the λ = 4 variants `A1_lam4_seed42`,
`A2_lam4_seed42` and `P_lam4_seed42`.

Score checkpoints with `scripts/evaluate.py --checkpoint`. A predictions CSV is used only
when passed with `--predictions`. Its report has no checkpoint hash, and the final test report
refuses it.

The [root README](../README.md) gives the commands. Checkpoint evaluation reconstructs
the model offline, strictly restores weights and uses TV2's deterministic condition datasets.
The CSV route accepts an existing export with one prediction per image and condition.
Both use the same classifier metrics and check the manifest. JSON records fractions,
condition/per-class CSV files use percent, and NPZ retains aligned IDs, labels, predictions
and available gate/agreement values. Each run directory keeps separate val and test files.

## Pilot and ablation review

Use clean and all nine seen validation conditions. Read the per-seed selection scores in
`tables/run_index.csv` and the matched-seed selection deltas in `tables/ablation.csv`.
Compare P with both B2 and A2. If both comparisons improve, review clean loss and latency
before retaining P. If A2 leads, examine the agreement input and these models' gate
distributions. If B2 leads, document the negative finding and check the data and losses
on validation. Record the team's actual choice and config in `docs/decisions.md`.
The report generator does not freeze the design.

## Final evidence

The aggregation command accepts complete, real evaluations using canonical split IDs.
It checks suite, class mapping, sample counts and split hashes across runs. Different
training seeds are independent runs; report each model's mean, sample SD and seed list.
Paired statistics use seeds shared by the two models. Resample source image IDs across
all severity levels and seeds jointly. The 95% percentile interval describes variability
across images conditional on the observed seeds. Exact two-sided McNemar results are
exploratory per condition and seed; they are not multiplicity-adjusted.

Figures show severity, corruption family, row-normalized confusion and available gate
weights. Seen and held-out (unseen) families are kept apart in the severity curves, the
confusion matrices (`confusion_seen`, `confusion_unseen`) and the per-class F1 changes.
A matched B2/P comparison also exports counts of four correctness outcomes,
per-class F1 changes and deterministic examples from the lowest shared seed. Supplying
the original image root adds an illustrated grid. Inspect the paired images before
attributing an error to texture, scale or blur. Supplying a timing CSV adds the clean
quality/latency plot. Benchmarks time model forwards at batch 1 and 64 with CUDA
synchronization, fixed inputs and one precision/hardware setting per CSV. CPU memory is
left blank. Run AMP separately with `--precision amp --out <fresh.csv>`.

Review the generated paper's abstract, tables, figures, limitations and interpretation,
include unsuccessful experiments, add all authors' sections and verify citations. The
report requires the real checkpoints/predictions and measured timing to support claims.
