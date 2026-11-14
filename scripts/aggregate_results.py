"""runs/*/eval_*.json -> results/tables/*.csv and paper/tables/*.tex (mean +- SD over seeds).

Paper tables are generated, never typed by hand.

Owner: TV4.  Usage:
    python scripts/aggregate_results.py --split test
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--runs-dir", default="runs")
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
