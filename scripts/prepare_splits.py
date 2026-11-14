"""Build data/splits/{train,val,test}.txt + classes.txt + manifest.csv + SHA256SUMS.

Uses the TorchGeo RESISC45 split lists (Neumann et al., 60/20/20 = 18,900 / 6,300 / 6,300).
Fails loudly unless there are exactly 31,500 images, 45 classes and 700 images per class.

Owner: TV2.  Usage:
    python scripts/prepare_splits.py --root data/raw/NWPU-RESISC45
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="data/splits")
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
