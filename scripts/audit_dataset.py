"""Dataset audit: counts, corrupt files, exact (sha256) and near (pHash) duplicates across splits.

Writes results/tables/dataset_audit.csv and a short report for docs/decisions.md.

Owner: TV2.  Usage:
    python scripts/audit_dataset.py --max-hamming 4
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", default="data/splits/manifest.csv")
    p.add_argument("--max-hamming", type=int, default=4)
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
