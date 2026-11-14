# Data: NWPU-RESISC45

**License:** CC BY-NC 4.0 (non-commercial, attribution). Images are **not** committed to this repo.
Cite: G. Cheng, J. Han, X. Lu, "Remote Sensing Image Scene Classification: Benchmark and State of the Art", *Proc. IEEE* 105(10), 2017.

## Get the images

**Source used by the team:** the TorchGeo mirror (decision logged in `docs/decisions.md`, 2026-11-14).
Either let TorchGeo download it, or fetch the four files by hand from
`https://hf.co/datasets/isaaccorley/resisc45/resolve/883edc0eee77b2c84225472f10f126e3ed83fa6e/<file>`
into `data/raw/` and unzip the archive there:

| File | SHA256 (matches `torchgeo/datasets/resisc45.py`) |
|---|---|
| `NWPU-RESISC45.zip` | `beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53` |
| `resisc45-train.txt` | `ecfa963be4d85eac83665f8be8634abcb4fe6f3546472cc0e87999e2cab4449b` |
| `resisc45-val.txt` | `08d81f642526bec240589000af7f49a47e8d071a6e7925b0f36246a78ab64342` |
| `resisc45-test.txt` | `e0927e80130b47317a2f18520d98382b6fc56f0d3edd3345140f7d02267c3805` |

Expected layout (31,500 JPEGs, 256×256 RGB):

```
data/raw/
  NWPU-RESISC45.zip  resisc45-{train,val,test}.txt
  NWPU-RESISC45/
    airplane/airplane_001.jpg ... airplane_700.jpg
    ... (45 class folders)
```

## Splits (committed, do not regenerate)

`data/splits/` is built once by `scripts/prepare_splits.py` and committed:

| File | Content |
|---|---|
| `classes.txt` | the 45 class folder names, sorted; line index = label |
| `train.txt` / `val.txt` / `test.txt` | `class/class_nnn.jpg`, sorted: 18,900 / 6,300 / 6,300 |
| `manifest.csv` | `image_id,class,split,sha256,phash` for all 31,500 images |
| `SHA256SUMS` | hashes of the five files above (`sha256sum -c SHA256SUMS`) |

The files are UTF-8 with LF line endings, and `.gitattributes` keeps them LF on Windows.
Runs log `sha256(manifest.csv)` = `98711fa6b2dfa3d2e2f0d08b6cff3b0e455fd74ca59e6f55a7e02d2d9a17488e`.

To check that a local copy (another laptop, Kaggle, Colab) matches the team's data, run these. Both are read-only towards `data/splits`:

```
python scripts/prepare_splits.py --root data/raw/NWPU-RESISC45 --check   # rebuilds in a temp dir and compares bytes
python scripts/audit_dataset.py                                          # re-hashes every image against manifest.csv
```

## What the audit found (`results/tables/dataset_audit.md`)

- 31,500 images, 45 classes × 700, all decodable 256×256 RGB JPEGs.
- **The TorchGeo split is not class-stratified.** Per class, train has 391–460 images, val 117–178 and test 115–169.
  Accuracy and macro-F1 therefore weight classes differently, so report both.
- **Duplicates:** there are 8 byte-identical pairs and 2 near-identical pairs, all within the same class. 4 of them cross splits:
  `palace_224` (test) = `palace_439` (train); `airport_243`, `airport_361` (val) = `airport_397`, `airport_509` (train);
  `island_345` (val) ≈ `island_142` (train). See `results/tables/dataset_duplicates.csv` and `results/figures/dataset_near_duplicates.png`.
  How to handle them is the "(proposed)" rule in `docs/protocol.md` §1, which must be fixed before any test result.
- **All source files are JPEG quality ≈ 75** (IJG-equivalent). The eval suite's JPEG L1 (q=80) is therefore a mild re-compression.
  See the PSNR/SSIM numbers in `results/tables/corruption_calibration.csv`.
- Train RGB mean/std is [0.368, 0.381, 0.343] / [0.203, 0.185, 0.185]. We still normalise with ImageNet statistics (pretrained backbone, nothing fit on data).

## Loading in code

```python
from rgmfa.data.dataset import RESISC45, build_train_dataset, condition_datasets
ds = RESISC45("data/raw/NWPU-RESISC45", "val")      # item: image [3,224,224], label, image_id
train = build_train_dataset(cfg)                     # wired from the merged config (two_view, corruption, fraction)
loaders_in = condition_datasets(cfg, "val")          # {("clean",-1): ds, ("jpeg",2): ds, ...}, seen only
```
