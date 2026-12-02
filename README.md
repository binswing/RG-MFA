# RG-MFA: Reliability-Gated Multi-Scale Feature Aggregation

CO3133 Deep Learning and Applications, group assignment (4 members).
Robust 45-class aerial scene classification on NWPU-RESISC45 under synthetic corruptions, with a ResNet-18 backbone.
"RG-MFA" is a working title: check `docs/novelty_matrix.md` before claiming novelty.

## Repository layout

```
RG-MFA/
├── configs/
│   ├── base.yaml                  shared defaults (plan §9)
│   ├── corruptions/
│   │   ├── train_seen.yaml        seen families, continuous severities (train only)
│   │   └── eval_suite.yaml        frozen 5 families × 3 levels (+ version, fingerprint)
│   └── experiments/               one file per row of the ablation matrix
│       B0  B1  B2  A0*  A1  A1c*  A2  P  X_augmix*      (* = added by the plan review)
├── data/
│   ├── README.md                  how to download, license, layout
│   ├── raw/                       images (git-ignored)
│   └── splits/                    train/val/test/classes.txt, manifest.csv, SHA256SUMS (committed)
├── docs/
│   ├── protocol.md                pre-registered endpoints, selection rule, decision rules, test log
│   ├── decisions.md               decision log; "DESIGN FREEZE" entry unlocks --split test
│   └── novelty_matrix.md          related-work comparison (TV1)
├── rgmfa/                         importable package (pip install -e .)
│   ├── data/      dataset.py, splits.py, transforms.py, corruptions.py          TV2
│   ├── models/    backbone.py, baseline.py, fusion.py, multiscale.py            TV1 + TV3
│   ├── losses.py                  CE + JS consistency                            TV3
│   ├── metrics.py                 accuracy, macro-F1, condition means            TV4
│   ├── engine/    trainer.py, evaluator.py                                       TV3 / TV4
│   └── utils/     config.py, seed.py, runlog.py
├── scripts/                       thin CLIs (one job each, Windows-safe __main__ guard)
│   download_data  verify_data  prepare_splits  audit_dataset  preview_corruptions  calibrate_severity
│   calibrate_unseen  corruption_table  check_pipeline  train  evaluate  run_matrix
│   benchmark_efficiency  aggregate_results  stats  make_figures  gate_health  hf_runs
│   molab/         notebook cells, install, environment check and background jobs for molab
├── tests/                         plan checklist §13.1 as pytest (CPU only, no data needed)
├── notebooks/                     EDA / scratch only; nothing the paper depends on
├── runs/<config>_seed<seed>/      config snapshot, log.csv, eval_*.json, meta.json (weights git-ignored)
├── results/{tables,figures}/      aggregated outputs (generated)
├── paper/                         LNCS source; tables/ and figures/ are generated
└── .github/workflows/tests.yml    CI: pytest on CPU
```

## Setup

Reference environment: Python 3.14, torch 2.14.1 + torchvision built for **CUDA 12.6** (`cu126`).
cu126 is the team default because CUDA 13 builds drop older GPUs such as Kaggle's P100; any driver
supporting CUDA ≥ 12.6 works. On Kaggle/Colab keep the preinstalled torch and only run `pip install -e .`.
That step replaces the preinstalled Pillow and OpenCV with the pinned versions, because corrupted images must be
byte-identical on every machine. `scripts/verify_data.py` checks this against the eval-suite fingerprint.

```
python -m venv .venv
.venv\Scripts\activate                # Windows; source .venv/bin/activate elsewhere
# install torch + torchvision for your CUDA version (command from pytorch.org/get-started), then:
pip install -e ".[dev]"
# or reproduce the exact package set:  pip install -r requirements-lock.txt && pip install -e . --no-deps
python scripts/smoke_test.py           # env + GPU check, ResNet-18 one-batch, overfit, throughput/VRAM
pytest -q
```

`scripts/smoke_test.py` writes `results/env/smoke_<gpu>.json`; commit it so the team can compare machines.

## Data

See [data/README.md](data/README.md). On every machine (laptop, Kaggle, Colab):

```
python scripts/download_data.py      # pinned TorchGeo files, SHA256-verified, unzipped into data/raw/
python scripts/verify_data.py        # images + data/splits match the committed manifest (also after git pull)
```

`data/splits/` (split lists, duplicate exclusions, manifest) is committed: never regenerate or edit it locally.
TV2 maintains it with `prepare_splits.py`, `audit_dataset.py` and `preview_corruptions.py`. The corruption levels come from
`calibrate_severity.py` (seen levels, from B0's val accuracy) and `calibrate_unseen.py` (unseen levels, matched to the
seen families' mean SSIM, no model). `preview_corruptions.py` reports PSNR/SSIM for the suite and draws the preview grid. `corruption_table.py`
generates the parameter table `results/tables/corruption_parameters.md` from the yaml. `check_pipeline.py` checks the splits,
train/test leakage, the input items, the normalisation and the corrupted samples on the real data, using the experiment configs.
It writes `results/tables/pipeline_check.md` and needs the audit's duplicate table first.

## Train

Each run trains one config with one seed into `runs/<name>_seed<seed>/`. The folder holds
`config.yaml` (resolved), `meta.json`, `log.csv` (one row per epoch), `last.pt` (for resuming) and
`best.pt` (the epoch with the best validation selection score). An interrupted run continues from
`last.pt` when the same command is started again.

```sh
python scripts/train.py --config configs/experiments/B0_resnet18.yaml --seed 42
python scripts/run_matrix.py --configs B0 B1 B2 --seeds 42          # train + val evaluation, skips finished runs
python scripts/train.py --config configs/experiments/B2_aug_js.yaml --seed 42 --variant lam12 --set train.consistency_lambda=12.0
```

`--set section.key=value` overrides the config, and the run's `config.yaml` records it. Use `--variant` for runs
outside the main matrix (λ grid, data fraction), so the report lists them separately. `run_matrix.py` takes
`--variant` too. When a run fails, `run_matrix.py` goes on with the next one and exits with code 1 at the end,
listing the failed runs. It skips a finished run only when the run's `config.yaml` matches what it would train now
(the data folder, worker count and eval batch size may differ); a run trained with other settings is a failed run,
and the `[fail]` line names the settings that differ.
**Windows:** each DataLoader worker loads PyTorch and CUDA and commits about 1.2 GB. On a 16 GB machine, use
`--set data.num_workers=2` or enlarge the page file. Four workers ran out of memory there.
Timings and VRAM are in [docs/tv3-phase2.md](docs/tv3-phase2.md).

## Checkpoint storage

Weights and prediction arrays are git-ignored. They are kept in the private Hugging Face repo
[`DL-261/rgmfa-runs`](https://huggingface.co/DL-261/rgmfa-runs) (organization `DL-261`, team members only), under
the same paths as in `runs/`. Git keeps each run's small files: config, meta, log and evaluation reports.

| File | Upload |
| --- | --- |
| `best.pt` | Always: the test evaluation and the efficiency benchmark load it |
| `predictions_<split>.npz` | Always: the paired statistics and error analysis read it |
| `last.pt` | Only to continue an unfinished run on another machine |

The member who trained a run uploads it once `run_matrix.py` has trained and evaluated it. The `hf` CLI is not a project
dependency: `pip install -U huggingface_hub` (preinstalled on Kaggle and Colab).

```sh
hf auth login      # once per machine; on Kaggle/Colab store the token as the secret HF_TOKEN instead
hf upload DL-261/rgmfa-runs runs/B1_seed42/best.pt B1_seed42/best.pt --commit-message "B1_seed42"
hf upload DL-261/rgmfa-runs runs/B1_seed42/predictions_val.npz B1_seed42/predictions_val.npz --commit-message "B1_seed42"
```

Download into `runs/`, where the tools expect the files:

```sh
hf download DL-261/rgmfa-runs --include "B1_seed42/*" --local-dir runs
```

Check a downloaded `best.pt` against the committed record. `sha256sum runs/<id>/best.pt` (PowerShell:
`Get-FileHash runs/<id>/best.pt`) must equal `metadata.checkpoint_sha256` in the run's `eval_val.json`, which is
also in `experiments/index.csv`. The report tools compare each `.npz` with `paired_predictions_sha256` themselves.
At the design freeze, tag the repo (`hf repos tag create DL-261/rgmfa-runs design-freeze`), so the test evaluation
uses exactly the frozen weights. The Hub's commit history keeps anything that is later overwritten.

One-time setup by an organization admin: `hf repos create DL-261/rgmfa-runs --type model --private`. Give members
who train write access and the others read access. Never put a token in a notebook, a config or git.

## Train on molab

molab (marimo's cloud notebooks) has a 96 GB Blackwell GPU and 20 CPUs. [scripts/molab/README.md](scripts/molab/README.md)
has the six notebook cells, the two molab secrets they read (`GITHUB_TOKEN`, read-only for this repo; `HF_TOKEN`, write
access to `DL-261/rgmfa-runs`) and what to do when a step fails. molab keeps its own torch build (2.11 with CUDA 13; the
cu126 pin has no kernels for its GPU). Before anything trains, it checks Pillow, OpenCV and numpy against
`requirements-lock.txt`, every image's sha256 and the suite fingerprint against the laptops' value (protocol §2).

There, `run_matrix.py --runs-dir /tmp/rgmfa-runs --hf-repo DL-261/rgmfa-runs --hf-prefix molab/` stores each run under
`molab/<run>/` as soon as it is evaluated: every file except `last.pt`, in one commit. Runs already stored with the same
config are skipped, so a new session carries on, and a folder that exists in the repo is never written again. `--hf-repo` refuses a
`--runs-dir` inside the repo, whose `runs/` holds the laptop runs' committed files. To commit the small files from a
laptop:

```sh
hf download DL-261/rgmfa-runs --include "molab/B2_lam1_seed42/*" --exclude "*.pt" --local-dir <folder>
```

## TV4 phase-2 deliverables

The [TV4 phase-2 handoff](docs/tv4-phase2.md) covers clean/seen checkpoint
scoring, confusion matrices, Accuracy by severity and automatic CSV tables.
The phase-2 acceptance baseline B0 already has 25 epochs and a validation
report under suite v1. Full B1/B2 training is a later experiment step.

Render one run's saved validation report without training or downloading weights:

```sh
python scripts/plots.py --run runs/B0_seed42 --out results/phase2_b0_v1_reproduced
```

The committed example is [results/phase2_b0_v1](results/phase2_b0_v1/README.md).
The exporter needs only `eval_val.json`, preserves its suite/checkpoint
provenance and writes PNG/PDF confusion and severity figures plus CSV tables.
Use a fresh output directory; see [verification](docs/tv4_verification.md).
`plots.py` is for inspecting a single run. The paper's tables and figures come only from
`aggregate_results.py` and `make_figures.py` (below), which combine all runs and check that they share one suite.

## TV4 phase-3 primary validation

The primary TV4 handoff uses the user's independently completed CPU evaluation
of B0/B1/B2/P seed 42. TV3 supplied training/checkpoints; original training
records retain that attribution. See [the Phase-3 handoff](docs/tv4-phase3.md)
and [the primary report](results/tv4_phase3/README.md).

Primary inputs: `runs/tv4_phase3_cpu/`. Main scores, figures and error examples:
`results/tv4_phase3/`. TV3's original `runs/` reports are retained as references.
The new `scripts/tv4_handoff.py` packages exact evaluation bytes, checks sources
and rebuilds the full report without training or inference. Reproduction and
private binary backup instructions are in the handoff. No test/unseen evaluation
is included and nothing has been pushed for this local change.

## Evaluate checkpoints

Run commands from the repository root. Training writes the validation-selected checkpoint
as `runs/<model>_seed<seed>/best.pt`, with `state_dict` and the resolved `config`.
See the [experiment plan](docs/experiment_plan.md) for the run matrix and checkpoint handoff.

```sh
python scripts/evaluate.py --run runs/B0_seed42 --checkpoint best.pt --split val
python scripts/aggregate_results.py --split val
python scripts/make_figures.py --split val
```

Repeat the evaluation command for each available run before generating the report.
For the gated models (A2, P), `python scripts/gate_health.py --run runs/A2_seed42 runs/P_seed42` checks the gate.
It reads the saved predictions and reports gate collapse, input conditioning (`gate_mi`) and the clean-to-corrupted gate shift.
Use `--data-root` if the images are stored elsewhere. Use `--batch-size` and
`--workers` to fit the evaluation to the machine. Alternatively supply
`--predictions FILE.csv` with columns `image_id,y_true,y_pred,condition,level_idx`.
A CSV is only used when passed explicitly. Its report records no checkpoint hash, and
the final test report accepts checkpoint-scored runs only.
The evaluator compares every image and label with the split list and keeps one set
of outputs per run and split. Figures and tables go to `results/report_val/`.
Name run directories `<Model>_seed<N>`. Variants such as the λ grid are
`<Model>_<variant>_seed<N>` (e.g. `B2_lam12_seed42`), and the report lists them
separately (see the [experiment plan](docs/experiment_plan.md)).

To verify the evaluation pipeline without training or downloading RESISC45:

```sh
python -m pytest tests/test_metrics.py tests/test_metrics_extended.py tests/test_evaluator.py tests/test_evaluation_templates.py tests/test_tv4_pipeline.py -q
python scripts/evaluate.py --run runs/TV4_smoke --predictions examples/tv4/predictions.csv --classes examples/tv4/classes.txt --manifest examples/tv4/val.txt --allow-partial --data-kind synthetic_smoke
```

## Reproduce the final report

After the team records the design freeze and pins the corruption fingerprint,
run test evaluation once on each selected checkpoint. Record each access in
`docs/protocol.md`. The following example assumes B2, A2 and P are available.
Evaluate the other completed runs under the same protocol.

```sh
python scripts/evaluate.py --run runs/B2_seed42 --checkpoint best.pt --split test
python scripts/evaluate.py --run runs/A2_seed42 --checkpoint best.pt --split test
python scripts/evaluate.py --run runs/P_seed42 --checkpoint best.pt --split test
python scripts/benchmark_efficiency.py --runs runs/B2_seed42 runs/A2_seed42 runs/P_seed42 --device cuda
python scripts/aggregate_results.py --split test --efficiency results/tables/efficiency.csv
python scripts/stats.py --a P --b B2 --split test
python scripts/stats.py --a P --b A2 --split test
python scripts/make_figures.py --split test --data-root data/raw/NWPU-RESISC45 --efficiency results/tables/efficiency.csv
```

The generated bundle contains CSV tables and a standalone paper source tree.
Compile `results/report_test/paper/main.tex` following the [LNCS instructions](paper/README.md).
`--output-root` (tables), `--out` (figures/statistics/timing) and `--runs-dir`
allow separate report versions. Choose fresh output paths when adding runs
to a comparison. Trained checkpoints are not distributed publicly; team members fetch them from the private
repo described under [Checkpoint storage](#checkpoint-storage).

## Ground rules

- The test split is used once, after the design freeze. Every access goes into `docs/protocol.md` §6.
- Unseen corruption families are never used for selection or tuning.
- Every run writes its config, seed, git commit, split hash, suite version and hardware to `runs/<id>/meta.json`.
- One feature branch per task; any PR touching `rgmfa/data`, `rgmfa/models` or `rgmfa/engine` gets a review from another member.
- Windows: DataLoader workers use spawn, so keep transforms picklable (no lambdas) and keep entry points under `if __name__ == "__main__":`.

## License

Code: `<choose, e.g. MIT>`. Data: CC BY-NC 4.0 (not redistributed here). Pretrained weights: torchvision ImageNet ResNet-18.
