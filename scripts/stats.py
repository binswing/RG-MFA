"""Paired comparisons on identical image IDs: McNemar test + bootstrap 95% CI.

Bootstrap resamples IMAGE IDs (all corruptions of one image move together). Implements the
decision rules written in docs/protocol.md (e.g. P vs A2, P vs B2).

Owner: TV4.  Usage:
    python scripts/stats.py --a P --b A2 --split test --n-boot 10000
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n-boot", type=int, default=10000)
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
