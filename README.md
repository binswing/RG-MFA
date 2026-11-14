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
│   prepare_splits  audit_dataset  preview_corruptions  train  evaluate  run_matrix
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

```
py -3.14 -m venv .venv
.venv\Scripts\activate                # Windows; source .venv/bin/activate elsewhere
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[dev]"
# or reproduce the exact package set:  pip install -r requirements-lock.txt && pip install -e . --no-deps
python scripts/smoke_test.py           # env + GPU check, ResNet-18 one-batch, overfit, throughput/VRAM
pytest -q
```

`scripts/smoke_test.py` writes `results/env/smoke_<gpu>.json`; commit it so the team can compare machines.

## Data

See [data/README.md](data/README.md), then:

```
python scripts/prepare_splits.py --root data/raw/NWPU-RESISC45
python scripts/audit_dataset.py
python scripts/preview_corruptions.py --n 8
```

## Train and evaluate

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

Checkpoints: `<link to Hugging Face Hub / Drive folder + SHA256>`.

## Ground rules

- The test split is used once, after the design freeze. Every access goes into `docs/protocol.md` §6.
- Unseen corruption families are never used for selection or tuning.
- Every run writes its config, seed, git commit, split hash, suite version and hardware to `runs/<id>/meta.json`.
- One feature branch per task; any PR touching `rgmfa/data`, `rgmfa/models` or `rgmfa/engine` gets a review from another member.
- Windows: DataLoader workers use spawn, so keep transforms picklable (no lambdas) and keep entry points under `if __name__ == "__main__":`.

## License

Code: `<choose, e.g. MIT>`. Data: CC BY-NC 4.0 (not redistributed here). Pretrained weights: torchvision ImageNet ResNet-18.
