# RG-MFA: Reliability-Gated Multi-Scale Feature Aggregation

CO3133 Deep Learning and Applications, group assignment (4 members).
Robust 45-class aerial scene classification on NWPU-RESISC45 under synthetic corruptions, with a ResNet-18 backbone.
RG-MFA fuses three feature levels with a learned gate that also sees how well the levels agree with each other.

## Results

Accuracy in % on the test split (6,298 images), mean ± SD over the training seeds 42, 123 and 2026. *Seen* are the three corruption
families used in training (noise, blur, JPEG); *unseen* are motion blur and haze, the primary endpoint.

| Model | What it is | Clean | Seen | Unseen |
|---|---|---|---|---|
| B0 | ResNet-18, clean training | 95.33 ± 0.28 | 74.90 ± 0.84 | 78.90 ± 1.80 |
| B1 | B0 + seen corruptions in training | 95.51 ± 0.06 | 94.03 ± 0.08 | 84.80 ± 0.78 |
| B2 | B1 + consistency loss (baseline: same training as P) | 95.56 ± 0.19 | 94.19 ± 0.10 | 84.41 ± 0.90 |
| A0 | B2 + projection head on `layer4` | 95.48 ± 0.33 | 94.17 ± 0.15 | 84.53 ± 0.43 |
| A1 | B2 + uniform fusion of three layers | 95.57 ± 0.14 | 94.16 ± 0.06 | 84.57 ± 0.49 |
| A2 | B2 + learned gate | 95.48 ± 0.17 | 94.02 ± 0.17 | 84.36 ± 0.35 |
| P | **RG-MFA:** A2 + agreement scores | 95.43 ± 0.12 | 94.00 ± 0.14 | **85.03 ± 0.62** |

- Under the rule fixed before the test, RG-MFA (P) beats B2 on the unseen corruptions by 0.62 pp (95 % interval over images
  0.41 to 0.83) and A2 by 0.68 pp (0.48 to 0.86), for 1.3 % more parameters.
- The gain is fragile: it comes from haze, it reverses at one of the three seeds, and an interval that also resamples the seeds
  includes zero. Most of the robustness comes from training on corruptions (B0 to B1).

Details and limits: [docs/tv3-phase5.md](docs/tv3-phase5.md). All outputs: [results/test/](results/test/README.md).

## Team

Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology. The documents call the members TV1 to TV4.

| Member | Name | Main responsibility |
|---|---|---|
| TV1 | Ho Quang Minh | Fusion heads, agreement and gate, novelty matrix, paper sections 1 to 3 |
| TV2 | Nguyen Tran Nhat Chau | Data splits and audit, duplicate removal, corruption suite and its calibration |
| TV3 (leader) | Nguyen Tuan Long | Training, losses, molab jobs, test evaluation, reviews and integration |
| TV4 | Tran Doan Thanh Tai | Metrics, evaluation pipeline, tables, figures and statistics, paper integration |

## Repository layout

```
RG-MFA/
├── configs/
│   ├── base.yaml                  shared defaults (plan §9)
│   ├── corruptions/
│   │   ├── train_seen.yaml        seen families, continuous severities (train only)
│   │   └── eval_suite.yaml        frozen 5 families × 3 levels (+ version, fingerprint)
│   └── experiments/               one file per row of the ablation matrix
│       B0  B1  B2  A0*  A1  A1c*  A2  P  X_augmix*      (* = optional controls; A1c and X were never trained)
├── data/
│   ├── README.md                  how to download, license, layout
│   ├── raw/                       images (git-ignored)
│   └── splits/                    train/val/test/classes.txt, manifest.csv, SHA256SUMS (committed)
├── docs/
│   ├── protocol.md                endpoints, selection and decision rules (fixed before the test), test log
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
│   calibrate_unseen  corruption_table  check_pipeline  check_test_suite  train  evaluate  run_matrix
│   benchmark_efficiency  aggregate_results  stats  make_figures  plots  compare_evaluations  gate_health  hf_runs  run_test  seed_sensitivity
│   molab/         notebook cells, install, environment check and background jobs for molab
├── tests/                         plan checklist §13.1 as pytest (CPU only, no data needed)
├── experiments/index.csv          one row per run: status, config, hardware, hashes, validation and test scores
├── examples/tv4/                  tiny synthetic predictions to try the evaluator without data
├── runs/<config>_seed<seed>/      config snapshot, log.csv, eval_*.json, meta.json, predictions_test.npz (weights git-ignored)
├── results/                       generated outputs; results/test/ holds the final test results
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
It writes `results/tables/pipeline_check.md` and needs the audit's duplicate table first. `check_test_suite.py` is the last check
before the test evaluation: the frozen suite, the images per condition, the test files with their corruptions, and the severities.
It loads no model and writes `results/tables/test_suite_check.md`.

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

## Trained models

Weights and validation predictions are too large for git. They are in the Hugging Face repo
[`DL-261/rgmfa-runs`](https://huggingface.co/DL-261/rgmfa-runs):

| Folder | Content |
| --- | --- |
| `molab/<run>/` | Every run of the paper, with `best.pt`: the 21 tested models and the λ runs |
| `B0_seed42/`, `B1_seed42/`, `B2_seed42/`, `P_seed42/` at the top level | Earlier laptop pilots, **not** the models of the paper |

To check a model on the validation split (clean images and the nine seen conditions), with the dataset in place:

```sh
pip install -U huggingface_hub
hf download DL-261/rgmfa-runs molab/P_seed42/best.pt molab/P_seed42/config.yaml --local-dir hf_runs
python scripts/evaluate.py --run hf_runs/molab/P_seed42 --split val --data-root data/raw/NWPU-RESISC45 --workers 2
python scripts/compare_evaluations.py --runs-dir hf_runs/molab --reference runs --out hf_runs/compare.csv
```

Keep `--workers` low on a laptop: each worker commits about 1.2 GB of memory, and the stored config asks for 16, the
setting of the training server. The last command compares the new scores with the committed ones. The SHA256 of `best.pt` must equal `checkpoint_sha256` in the
run's `eval_test.json`; the report tools check each `.npz` against its report in the same way. The Hugging Face repo is tagged
`design-freeze`: the test evaluation used exactly those weights. `last.pt` is only kept on the training machine, to resume a run.

Never put a token in a notebook, a config or git.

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
The laptop pilots, the three-epoch gate pilots (`*_pilot3ep*`) and the phase-2 example in `results/phase2_b0_v1/`,
which older notes in `docs/` mention, were removed from the repository on 2026-12-13; commit `e94f8c3` still has them.

`python scripts/plots.py --run runs/B0_seed42 --out <new folder>` renders one run's saved report (confusion and
severity figures, CSV tables) for inspection. The paper's tables and figures come only from `aggregate_results.py` and
`make_figures.py`, which combine all runs and check that they share one suite. To check evaluations made on another
machine against the original evaluations of the same checkpoints, run
`python scripts/compare_evaluations.py --runs-dir <folder of runs> --reference runs --out <new file>.csv`.
The validation report over all seven models and three seeds is [docs/tv4-phase3.md](docs/tv4-phase3.md), with its
outputs in `results/tv4_phase3/`.

To verify the evaluation pipeline without training or downloading RESISC45:

```sh
python -m pytest tests/test_metrics.py tests/test_metrics_extended.py tests/test_evaluator.py tests/test_evaluation_templates.py tests/test_tv4_pipeline.py -q
python scripts/evaluate.py --run runs/TV4_smoke --predictions examples/tv4/predictions.csv --classes examples/tv4/classes.txt --manifest examples/tv4/val.txt --allow-partial --data-kind synthetic_smoke
```

## Reproduce the final report

The design is frozen since 2026-12-11 (`docs/decisions.md`): P is the proposed method, and the 21 runs of the main matrix
are scored once each on the test split. `scripts/run_test.py` does this on molab ([cell 5](scripts/molab/README.md)): it
checks every checkpoint against the freeze, rehearses on validation, scores each run once and stores the result next to the
run in `DL-261/rgmfa-runs`. This was done on 2026-12-11: the results and their limits are in
[docs/tv3-phase5.md](docs/tv3-phase5.md), the outputs in `results/test/`.

The predictions of the 21 runs and the timing file are in git, so the tables, statistics and figures can be rebuilt on a CPU
in under a minute, without the weights:

```sh
python scripts/aggregate_results.py --split test --efficiency results/tv4_phase4/efficiency_gpu.csv --output-root results/report_test
python scripts/stats.py --a P --b B2 --split test --out results/report_test/P_vs_B2.json
python scripts/stats.py --a P --b A2 --split test --out results/report_test/P_vs_A2.json
python scripts/make_figures.py --split test --model P --baseline B2 --data-root data/raw/NWPU-RESISC45 --efficiency results/tv4_phase4/efficiency_gpu.csv --out results/report_test/paper/figures
```

`--data-root` is only needed for the example images in `errors.pdf`; leave it out if the dataset is not downloaded. The CSV
files in `results/report_test/tables/` must equal those in `results/test/tables/`. The timing file comes from
`benchmark_efficiency.py`, which needs the weights; run it only to time the models on another GPU.

The generated bundle contains CSV tables and a standalone paper source tree.
Compile `results/report_test/paper/main.tex` following the [LNCS instructions](paper/README.md).
`--output-root` (tables), `--out` (figures/statistics/timing) and `--runs-dir`
allow separate report versions. Choose fresh output paths when adding runs
to a comparison. The weights are described under [Trained models](#trained-models).

## Ground rules

- The test split is used once, after the design freeze. Every access goes into `docs/protocol.md` §6.
- Unseen corruption families are never used for selection or tuning.
- Every run writes its config, seed, git commit, split hash, suite version and hardware to `runs/<id>/meta.json`.
- One feature branch per task; any PR touching `rgmfa/data`, `rgmfa/models` or `rgmfa/engine` gets a review from another member.
- Windows: DataLoader workers use spawn, so keep transforms picklable (no lambdas) and keep entry points under `if __name__ == "__main__":`.

## What is ours and what is reused

Our own implementation: the fusion heads, the agreement scores and the gate (`rgmfa/models/fusion.py`, `multiscale.py`), the
losses (`rgmfa/losses.py`), the corruption suite and its calibration (`rgmfa/data/corruptions.py`), the duplicate audit, and the
training, evaluation and statistics code.

| Reused | Source and license | What we changed |
|---|---|---|
| ResNet-18 and its ImageNet weights | torchvision, BSD-3-Clause | Only the last layer is replaced; three stages are read out |
| NWPU-RESISC45 images | Cheng et al., 2017, CC BY-NC 4.0, from the TorchGeo mirror | Nothing; not redistributed |
| Train, validation and test lists | Neumann et al., 2019, through TorchGeo | Six cross-split duplicates removed |
| Idea of a Jensen-Shannon consistency loss | AugMix, Hendrycks et al., 2020 | Own code; one corrupted view, no augmentation chains |
| Idea of corruption families with severity levels | ImageNet-C, Hendrycks and Dietterich, 2019 | Own code, parameters and levels |
| `paper/llncs.cls`, `splncs04.bst` | Springer ([THIRD_PARTY.md](paper/THIRD_PARTY.md)) | Nothing |

Libraries: PyTorch, NumPy, pandas, scikit-learn, scikit-image, Pillow, OpenCV, ImageHash, Matplotlib, PyYAML and tqdm, with versions
in `requirements-lock.txt`.

## License

Code: [MIT](LICENSE). It does not cover the Springer files in `paper/` ([THIRD_PARTY.md](paper/THIRD_PARTY.md)) or the images:
NWPU-RESISC45 is CC BY-NC 4.0 and not redistributed here, apart from the sample images in the figures (Cheng et al., 2017).
Pretrained weights: torchvision ImageNet ResNet-18.
