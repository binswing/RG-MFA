# Data: NWPU-RESISC45

**License:** CC BY-NC 4.0 (non-commercial, attribution). Images are **not** committed to this repo.
Cite: G. Cheng, J. Han, X. Lu, "Remote Sensing Image Scene Classification: Benchmark and State of the Art", *Proc. IEEE* 105(10), 2017.

## Keeping every machine consistent

Everyone must train and evaluate on byte-identical images and the same split lists. Three rules guarantee that:

1. **One pinned source.** Images come only from the TorchGeo mirror at a fixed commit, verified by SHA256 (table below).
   `scripts/download_data.py` does this, so don't grab RESISC45 from Kaggle or another mirror.
2. **Raw images are read-only.** Nothing in `data/raw/` is ever edited, deleted or re-saved, not even duplicates.
   Every decision about the data (splits, exclusions) lives in the small committed files under `data/splits/`.
3. **`data/splits/` comes from git, never from your machine.** Only TV2 regenerates it (`prepare_splits.py`) and commits it.
   Everyone else gets it with `git pull`.

Each check is enforced:

| Check | Catches |
|---|---|
| `python scripts/verify_data.py` (all images, ~1 min) or `--sample 500` (seconds) | missing, extra or modified images; split files that differ from `SHA256SUMS` |
| `RESISC45(...)` refuses split files that don't match `SHA256SUMS` | hand edits, CRLF conversion, stale lists |
| `verify_data.py` and `condition_datasets(...)` compare 16 val probe images, decoded and corrupted under every eval condition, with the suite fingerprint | a Pillow/OpenCV/numpy version that changes decoded or corrupted pixels (e.g. Kaggle's preinstalled ones). Pillow and OpenCV are pinned in `requirements.txt` |
| Every run logs `sha256(manifest.csv)` (`rgmfa/utils/runlog.py`) | runs made on different data versions. Only compare runs with the same hash |
| CI test `test_committed_split_files_match_sha256sums` | a commit that changes split files without regenerating `SHA256SUMS` |

**On a new machine (laptop, Kaggle, Colab):**

```
git pull                                  # brings data/splits/
python scripts/download_data.py           # pinned files -> data/raw/, SHA256-verified, unzipped (skips what is already verified)
python scripts/verify_data.py             # must print OK, data version 8623eb00...a31e and the suite fingerprint
```

On Kaggle/Colab, put the data elsewhere with `--out` / `--root`. Set `data.root` in the config to match.
Run `verify_data.py --sample 500` at the start of each session.

**If the data changes** (for example, the team changes the duplicate rule): TV2 updates `exclusions.csv`, runs `prepare_splits.py`,
then `audit_dataset.py` and `verify_data.py`, and commits `data/splits/` along with a `docs/decisions.md` entry.
The manifest hash changes, so runs on the old version are visibly different in their logs.

## Pinned source files

`https://hf.co/datasets/isaaccorley/resisc45/resolve/883edc0eee77b2c84225472f10f126e3ed83fa6e/<file>`. These are the files and hashes in `torchgeo/datasets/resisc45.py`:

| File | SHA256 |
|---|---|
| `NWPU-RESISC45.zip` | `beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53` |
| `resisc45-train.txt` | `ecfa963be4d85eac83665f8be8634abcb4fe6f3546472cc0e87999e2cab4449b` |
| `resisc45-val.txt` | `08d81f642526bec240589000af7f49a47e8d071a6e7925b0f36246a78ab64342` |
| `resisc45-test.txt` | `e0927e80130b47317a2f18520d98382b6fc56f0d3edd3345140f7d02267c3805` |

Layout after `download_data.py`: `data/raw/NWPU-RESISC45/<class>/<class>_<nnn>.jpg`, with 45 folders of 700 JPEGs (256×256 RGB).

## `data/splits/` (committed)

| File | Content |
|---|---|
| `classes.txt` | the 45 class folder names, sorted; line index = label |
| `train.txt` / `val.txt` / `test.txt` | IDs used, `class/class_nnn.jpg`, sorted: **18,900 / 6,296 / 6,298** |
| `exclusions.csv` | the 6 val/test images removed as cross-split duplicates, with their twin and the evidence |
| `manifest.csv` | all 31,500 images: `image_id,class,split,sha256,phash` (split = `excluded` for the six) |
| `SHA256SUMS` | hashes of the six files above (`sha256sum -c SHA256SUMS`) |

The source split is TorchGeo's (Neumann et al.) 18,900 / 6,300 / 6,300 minus `exclusions.csv`. The files are UTF-8 with LF line endings,
and `.gitattributes` keeps them LF on Windows. Data version = `sha256(manifest.csv)` =
`8623eb0073ba0a5084d6d51ea51853bc3a0d873582343e954718b165505da31e`.

## What the audit found (`results/tables/dataset_audit.md`)

- 31,500 images, 45 classes × 700, all decodable 256×256 RGB JPEGs.
- **The TorchGeo split is not class-stratified.** Per class, train has 391–460 images, val 117–178 and test 115–169.
  Accuracy and macro-F1 therefore weight classes differently, so report both.
- **Duplicates.** The search uses exact sha256, plus pHash over all 8 flips/rotations, because training uses flips and rot90,
  so a rotated copy leaks like an identical one. It found 8 exact and 6 near pairs, 7 of them across splits. Visual review confirmed 6:

  | Excluded | Duplicate of | How |
  |---|---|---|
  | `palace_224` (test) | `palace_439` (train) | identical file |
  | `airport_243` (val) | `airport_397` (train) | identical file |
  | `airport_361` (val) | `airport_509` (train) | identical file |
  | `island_345` (val) | `island_142` (train) | re-compressed copy |
  | `industrial_area_503` (val) | `industrial_area_273` (train) | rotated 90° |
  | `dense_residential_175` (test) | `dense_residential_638` (val) | rotated 270°, 1 px shift |

  The 7th candidate (`sea_ice_533` / `storage_tank_277`) is a pHash collision between different scenes, so it is not excluded.
  Duplicates within one split (5 pairs in train and `airport_050` = `airport_420` in val) are not leakage and are kept.
- **All source files are JPEG quality ≈ 75** (IJG-equivalent). The eval suite's JPEG L1 (q=80) is therefore a mild re-compression.
  See `results/tables/corruption_calibration.csv`.
- Train RGB mean/std is [0.368, 0.381, 0.343] / [0.203, 0.185, 0.185]. We still normalise with ImageNet statistics (pretrained backbone, nothing fit on data).

## Loading in code

```python
from rgmfa.data.dataset import RESISC45, build_train_dataset, condition_datasets
ds = RESISC45("data/raw/NWPU-RESISC45", "val")      # item: image [3,224,224], label, image_id
train = build_train_dataset(cfg)                     # wired from the merged config (two_view, corruption, fraction)
loaders_in = condition_datasets(cfg, "val")          # {("clean",-1): ds, ("jpeg",2): ds, ...}, seen only
```
