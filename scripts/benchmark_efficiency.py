"""Params, latency and peak VRAM per model on ONE machine.

Latency: batch 1 and batch 64, 50 warm-up + 200 timed iters, torch.cuda.synchronize(),
fp32 and AMP reported separately; also log GPU name, driver and torch versions.

Owner: TV4.  Usage:
    python scripts/benchmark_efficiency.py --runs runs/B2_seed42 runs/A2_seed42 runs/P_seed42
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 64])
    a = p.parse_args()
    raise NotImplementedError


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
