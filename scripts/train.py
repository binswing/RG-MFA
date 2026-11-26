"""Train one config with one seed -> runs/<name>_seed<seed>/ (or runs/<name>_<variant>_seed<seed>/).

The run directory is named after the config's `name` so TV4's report accepts it (rgmfa.engine.reports).
Use --variant for runs outside the main matrix, e.g. the lambda grid or a data fraction:
    python scripts/train.py --config configs/experiments/B2_aug_js.yaml --seed 42 --variant lam12 --set train.consistency_lambda=12.0
An interrupted run continues from last.pt when started again with the same arguments.

Owner: TV3.  Usage:
    python scripts/train.py --config configs/experiments/B0_resnet18.yaml --seed 42
    python scripts/train.py --config configs/experiments/P_rgmfa.yaml --seed 42 --set train.batch_size=16 train.grad_accum=2
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.trainer import train
from rgmfa.utils.config import load_config

VARIANT = re.compile(r"[a-z][a-z0-9.]*")


def run_id(cfg: dict, seed: int, variant: str | None) -> str:
    if variant and not VARIANT.fullmatch(variant):
        raise ValueError(f"--variant {variant!r}: lowercase letters, digits and dots, starting with a letter")
    return f"{cfg['name']}_{variant}_seed{seed}" if variant else f"{cfg['name']}_seed{seed}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. data.train_fraction=0.25")
    p.add_argument("--variant", help="run outside the main matrix, e.g. lam12 or frac25")
    p.add_argument("--runs-dir", default="runs")
    a = p.parse_args()
    try:
        cfg = load_config(a.config, a.set)
        run_dir = Path(a.runs_dir) / run_id(cfg, a.seed, a.variant)
    except (ValueError, KeyError, OSError) as error:
        p.error(str(error))
    result = train(cfg, a.seed, run_dir, provenance={"config_path": Path(a.config).as_posix(), "overrides": a.set,
                                                     "variant": a.variant})
    print(f"Done: {result['run_dir']}  best epoch {result['best_epoch']}  "
          f"selection {result['best_selection']:.4f}")


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
