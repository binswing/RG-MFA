"""Train one config with one seed -> runs/<name>_seed<seed>/.

Owner: TV3.  Usage:
    python scripts/train.py --config configs/experiments/P_rgmfa.yaml --seed 42 --set train.batch_size=16 train.grad_accum=2
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. data.train_fraction=0.25")
    p.add_argument("--runs-dir", default="runs")
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
