"""Run configs x seeds (train + val eval); skips runs whose best.pt and eval_val.json exist.

Owner: TV3.  Usage:
    python scripts/run_matrix.py --configs B0 B1 B2 A0 A1 A2 P --seeds 42
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
