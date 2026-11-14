# TV4 experiment plan and phase 1 handoff

Status: **pre-experiment**, 14 November 2026. Integration base: `origin/master` (`9b3be14`). This branch implements member 4's first milestone: metrics, an evaluation skeleton, LNCS source, experiment tracking and empty result tables. It does not implement another member's dataset, corruption, model or training module.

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

First run the six core variants B0/B1/B2/A1/A2/P at seed 42 on validation. Prioritize seeds 42,123,2026 for B2/A2/P: 12 core training runs if seed-42 configs remain unchanged. A0, A1c and X add three optional seed-42 runs. `experiments/index.csv` records planned/optional status; it contains no actual scores or checkpoint paths. A changed configuration gets a new run ID and cannot reuse an incompatible pilot as a final run.

Use the same split, pretrained weights, preprocessing, optimizer/scheduler policy, effective batch size and evaluation instances. Record steps, views per step, actual runtime/GPU-hours, tuning budget and epochs. Two-view training has extra compute even with the same epoch count. Keep negative results, aborted runs and changes of hypothesis visible.

## Data and corruption protocol

RESISC45 (audited by TV2, `results/tables/dataset_audit.md`): 31,500 RGB images, 45 classes, 700/class. The TorchGeo lists (18,900/6,300/6,300) minus 6 cross-split duplicates (`data/splits/exclusions.csv`) give **18,900/6,296/6,298**; read the counts from the split lists rather than hardcoding them. `data/splits/classes.txt` is authoritative for class ID order. Each split file contains one `class/image.jpg` per line. Do not hardcode a new class order in the evaluator.

TV2 must confirm access/license, duplicate/near-duplicate policy, label mapping, split SHA256 and preprocessing. If duplicates are excluded according to a rule fixed before testing, the actual evaluation manifest changes and the removed count must be reported. For real data the evaluator checks exact IDs/labels against the split list (default `data/splits/<split>.txt`, required for val and test alike); it does not assume a hardcoded count after exclusions.

The YAML currently contains:

| Family | Group | L1 | L2 | L3 |
|---|---|---|---|---|
| gaussian_noise | seen | sigma .03 | .07 | .12 |
| gaussian_blur | seen | sigma .8 | 1.6 | 2.4 |
| jpeg | seen | quality 80 | 50 | 20 |
| motion_blur | unseen | kernel 5 | 9 | 15 |
| haze | unseen | opacity .10 | .25 | .40 |

Software indices are 0,1,2; clean=-1. Corruption applies after resize to 224 and before ImageNet normalization. Evaluation seed 2026 is separate from training seeds; identical image ID/family/level must produce the same corrupted input across all models and training seeds. Keep JPEG encoder, blur kernel/padding, motion angle, haze color/formula and package versions in the corruption specification. Training uses the seen-only continuous ranges in `train_seen.yaml`.

Clean + nine seen validation conditions require 62,960 forward evaluations (6,296 × 10) on the full validation split; clean + all fifteen corrupted conditions require 100,768 (6,298 × 16) on the test split per training seed. The suggested extra unseen family in the YAML is only a comment. Adding it requires review/versioning and updates condition counts/mean weights; it is not silently part of this suite.

## Evaluation interfaces and artifacts

`rgmfa.metrics` preserves the existing `accuracy(pred,target)`, `macro_f1(pred,target,K)`, `confusion(pred,target,K)`, `mean_over_conditions(acc,families)`, `worst_condition(acc)` APIs. Detailed metrics and sample seed SD are also available. Definitions and limitations are in `docs/metrics.md`.

`evaluate_model(model, loaders, num_classes=45, device=...)` receives condition loaders with batch keys `image`, `label`, `image_id`. A model returns a logits tensor or the repository dict with `logits`, optional `gates`/`agreement`. TV3 loads the checkpoint and moves the model onto device; TV2 supplies deterministic preprocessing/loaders. The adapter uses eval/inference mode, checks shape/finite values and restores the previous train/eval flag. It collects optional [B,3] gate/agreement arrays for paired analysis.

Phase-1 CLI scores exported CSV, not a checkpoint directly. CSV schema:

```csv
image_id,y_true,y_pred,condition,level_idx
airplane/airplane_001.jpg,0,0,clean,-1
airplane/airplane_001.jpg,0,1,gaussian_noise,0
```

One file must contain one model/checkpoint, training seed and split. Every condition uses exactly the same IDs and ground truths. Duplicate IDs, unknown conditions, invalid labels, missing clean and incomplete scope are errors. `--allow-partial` is for validation smoke only. Keep source predictions so later errors/statistics can be paired by image ID.

Pre-freeze reports contain only clean/seen scope. `suite_complete` means the selected scope is complete; `full_suite_complete` requires all seen/unseen conditions. Overall/worst/drop are undefined until the full suite exists; unseen is undefined until all unseen conditions exist. A partial smoke does not produce a checkpoint-selection score. These fields must not be mistaken for a full benchmark.

The CLI rejects test/unseen before a real `DESIGN FREEZE:` decision. The commented example in `docs/decisions.md` does not count. Final test requires real data, a full suite, an actual split list and suite fingerprint. The low-level measurement API does not itself inspect the decision log, so integration callers remain responsible for protocol compliance.

Artifacts preserve repository naming:

- `eval_val.json` / `eval_test.json`: raw fraction scores, 45-class confusion/per-class results, completeness, metadata and source-file hashes.
- `eval_<split>_conditions.csv`: condition Accuracy/Macro-F1 in percent.
- `eval_<split>_per_class.csv`: class precision/recall/F1 in percent, support.
- `predictions_<split>.npz`: `image_ids[N]`, `targets[N]`, `predictions[C,N]`, `conditions[C]`, `level_indices[C]`, `class_names[K]`, optional gates/agreement `[C,N,3]`. Arrays load with `allow_pickle=False`; IDs are sorted consistently.

Existing output artifacts are never overwritten. Checkpoint/config assembly and selection remain TV2/TV3 integration work: `--checkpoint` is provenance only in the CSV route, explicitly marked `checkpoint_inference=false`. Full automatic checkpoint evaluation is the next milestone; the current CLI fails clearly if the prediction export is absent.

## Tables, statistics and paper

`scripts/aggregate_results.py --init-templates` generates five empty CSV templates and four LNCS tables from the declared model/condition matrix. Existing files are protected. Use a fresh `--output-root` when regenerating. Automatic aggregation of measured multi-run results, figures and paired statistics remain later milestones. Never type research numbers manually into generated paper tables or use the synthetic smoke fixture as model evidence.

Compute condition means per training seed first, then mean ± sample SD across seeds. One seed has undefined SD. The proposed hypothesis rules in `docs/protocol.md` require a paired image-ID bootstrap CI; seed SD alone does not satisfy them. Resample all corruptions of an image together, retaining paired predictions across models. Do not infer significance from tiny positive deltas.

Efficiency later: same GPU/CPU, libraries, dtype and input size; batch 1 and batch 64 are separate settings. Suggested 50 warm-up, 200 timed iterations, three repetitions, synchronization for CUDA timing. State model-only versus end-to-end scope, mean/SD or median/p95, total/trainable parameters and allocated/reserved peak memory in GiB. Record actual hardware/runtime and compare quality/cost jointly. No efficiency numbers are available now.

Paper keeps `paper/sections/` ownership. TV4 adds metrics, provisional abstract, results templates, limitations and disclosure; TV1's introduction/related-work/method and TV2/TV3's dataset/training text remain pending. Official Springer class/style are bundled unchanged with provenance in `paper/THIRD_PARTY.md`. Do not modify margins, font sizes or claim novelty before the literature review.

## Acceptance and next handoffs

- Phase 1: metrics/tests, runnable CSV smoke, model adapter, empty tables, experiment index and LNCS source.
- TV2 next: real audited split/class lists, deterministic corruption implementation and reviewed fingerprint.
- TV3 next: working model/registry, checkpoint/config/meta convention and an initial trained checkpoint. Its independent remote branch has not been merged into this TV4 branch.
- TV4 next: assemble checkpoint/dataset CLI after those interfaces exist, then plots/aggregation/error analysis, final statistics and measured efficiency.
- Group review next: agree endpoint/selection/extra controls and record freeze before unseen/test. TV4 does not create a freeze decision on the group's behalf.

See `docs/tv4_verification.md` for exact checks and known baseline failures. Source-only LNCS delivery still requires compilation and visual inspection on Overleaf/TeX before any PDF submission.
