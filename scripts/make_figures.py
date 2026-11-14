"""All paper figures from results/: accuracy vs severity, per-family bars, 45x45 confusion,
accuracy vs latency, gate weights per corruption, error-case grid (not cherry-picked).

Owner: TV4.  Usage:
    python scripts/make_figures.py --out paper/figures
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="paper/figures")
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
