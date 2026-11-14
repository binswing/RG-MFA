"""Evaluate a run on clean + every corruption condition -> eval_<split>.json + predictions.

--split test only works after the design-freeze entry exists in docs/decisions.md.

Owner: TV4.  Usage:
    python scripts/evaluate.py --run runs/P_seed42 --split val
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--checkpoint", default="best.pt")
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
