# Data: NWPU-RESISC45

**License:** CC BY-NC 4.0 (non-commercial, attribution). Images are **not** committed to this repo.
Cite: G. Cheng, J. Han, X. Lu, "Remote Sensing Image Scene Classification: Benchmark and State of the Art", *Proc. IEEE* 105(10), 2017.

## Get the images

Use one of these and record which one in `docs/decisions.md`:
1. The official page: https://gcheng-nwpu.github.io/
2. TorchGeo `torchgeo.datasets.RESISC45(root, download=True, checksum=True)`, which also fetches the train/val/test split lists.
3. A Hugging Face mirror (plan ref. [7]). Verify the checksum and the license before using it.

Expected layout (31,500 JPEGs, 256×256):

```
data/raw/NWPU-RESISC45/
  airplane/airplane_001.jpg ... airplane_700.jpg
  airport/...
  ... (45 class folders)
```

## Build the splits (committed)

```
python scripts/prepare_splits.py --root data/raw/NWPU-RESISC45
python scripts/audit_dataset.py
```

This creates `data/splits/{train,val,test,classes}.txt`, `manifest.csv` (image_id, class, split, sha256, phash) and `SHA256SUMS`.
These are small text files: commit them. Their SHA256 goes into `docs/protocol.md`, and every run logs it.
