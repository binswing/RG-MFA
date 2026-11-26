"""Paired image-cluster bootstrap across shared training seeds."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.statistics import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=2026)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = compare(args.runs_dir, args.split, args.a, args.b, args.n_boot, args.bootstrap_seed)
    output = args.out or Path("results") / f"{args.split}_{args.a}_vs_{args.b}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(output)


if __name__ == "__main__":
    main()
