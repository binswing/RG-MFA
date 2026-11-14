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
│   download_data  verify_data  prepare_splits  audit_dataset  preview_corruptions  train  evaluate  run_matrix
│   benchmark_efficiency  aggregate_results  stats  make_figures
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
TV2 maintains it with `prepare_splits.py`, `audit_dataset.py` and `preview_corruptions.py`.

## Train and evaluate

**TV4 phase 1:** metrics, CSV evaluation/model adapter, empty result tables and LNCS source are now implemented. Checkpoint/data assembly still awaits the TV2/TV3 modules on the integration base. See [the experiment plan](docs/experiment_plan.md), [metric definitions](docs/metrics.md), [verification](docs/tv4_verification.md) and [LNCS instructions](paper/README.md).

Run the TV4 tests without downloading data or pretrained weights:

```
python -m pytest tests/test_metrics.py tests/test_metrics_extended.py tests/test_evaluator.py tests/test_evaluation_templates.py -q
python scripts/evaluate.py --run runs/TV4_smoke --predictions examples/tv4/predictions.csv --classes examples/tv4/classes.txt --manifest examples/tv4/val.txt --allow-partial --data-kind synthetic_smoke
```

The sample IDs/classes/predictions are artificial software fixtures, not RESISC45 measurements or B0/P results. It covers only clean and noise L1, so the report is partial and cannot be used for selection or research tables. Use a new output run directory on each invocation. The CLI keeps scores as fractions in JSON and percent in CSV, plus paired NPZ predictions. In this phase `--checkpoint` records provenance only; it does not load weights.

CSV columns are `image_id,y_true,y_pred,condition,level_idx`; levels are **0,1,2**, clean **-1**. Class IDs come from the ordered 45-line `classes.txt`. Pre-freeze validation excludes unseen families. `--include-unseen` and test require an actual design-freeze decision; the commented example does not unlock them. A complete final test also needs the reviewed suite fingerprint. Real-data evaluation of either split checks every image against `data/splits/<split>.txt` (or `--manifest`) and refuses to run without a split list, so a run that skipped images cannot produce a selection score. Paths in the reports are repo-relative (files outside the repo keep only their name, next to their SHA256).

Generate fresh blank tables in a separate directory (the checked-in templates already exist):

```
python scripts/aggregate_results.py --init-templates --output-root .test_tmp/fresh_templates
```

The rest of the commands below describe **later integration milestones**; they still depend on the dataset/training implementations. This phase does not claim that the complete training or research pipeline runs.

```
python scripts/train.py    --config configs/experiments/P_rgmfa.yaml --seed 42
python scripts/evaluate.py --run runs/P_seed42 --split val
python scripts/run_matrix.py --configs B0 B1 B2 A0 A1 A2 P --seeds 42                  # pilot, resumable
python scripts/train.py    --config configs/experiments/P_rgmfa.yaml --seed 42 --set data.train_fraction=0.25
```

The default batch (32 per view, 2 views, AMP) peaks at about 1.3 GB on ResNet-18, so a 4 GB laptop GPU is enough.
Measured compute on an RTX 2050: about 1 GPU-hour per 25-epoch two-view run, excluding data loading (see `results/env/`).

## Reproduce the paper

```
python scripts/evaluate.py --run runs/<id> --split test    # only after the DESIGN FREEZE entry in docs/decisions.md
python scripts/aggregate_results.py --split test
python scripts/stats.py --a P --b A2 --split test
python scripts/benchmark_efficiency.py --runs runs/B2_seed42 runs/A2_seed42 runs/P_seed42
python scripts/make_figures.py
```

Checkpoints: pending a real shared storage URL and SHA256 from TV3. No trained checkpoint is supplied by the TV4 phase-1 branch.

## Ground rules

- The test split is used once, after the design freeze. Every access goes into `docs/protocol.md` §6.
- Unseen corruption families are never used for selection or tuning.
- Every run writes its config, seed, git commit, split hash, suite version and hardware to `runs/<id>/meta.json`.
- One feature branch per task; any PR touching `rgmfa/data`, `rgmfa/models` or `rgmfa/engine` gets a review from another member.
- Windows: DataLoader workers use spawn, so keep transforms picklable (no lambdas) and keep entry points under `if __name__ == "__main__":`.

## License

Code: `<choose, e.g. MIT>`. Data: CC BY-NC 4.0 (not redistributed here). Pretrained weights: torchvision ImageNet ResNet-18.
