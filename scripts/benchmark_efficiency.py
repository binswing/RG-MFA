"""Measure model-only forward passes from trained checkpoints on one machine."""
import argparse
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.evaluator import file_sha256, load_checkpoint
from rgmfa.engine.reports import write_csv


def measure(run, device, batch_sizes, warmup=50, iterations=200, repeats=3, precision="fp32"):
    device = torch.device(device)
    cuda = device.type == "cuda"
    if precision == "amp" and not cuda:
        raise ValueError("AMP benchmark requires a CUDA device (float16)")
    if min(*batch_sizes, iterations, repeats) < 1 or warmup < 0:
        raise ValueError("Batch sizes, iterations and repeats must be positive and warmup nonnegative")
    path = Path(run) / "best.pt"
    model, cfg = load_checkpoint(path, device)
    size = cfg.get("data", {}).get("image_size", 224)
    driver = None
    if cuda and shutil.which("nvidia-smi"):
        query = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, check=False)
        driver = next(iter(query.stdout.splitlines()), None)
    common = dict(run_id=path.parent.name, model_id=cfg["name"], checkpoint_sha256=file_sha256(path),
                  device=torch.cuda.get_device_name(device) if cuda else (platform.processor() or platform.machine()),
                  torch_version=str(torch.__version__), cuda_version=torch.version.cuda, driver=driver,
                  threads=torch.get_num_threads(), dtype=precision, image_size=size,
                  warmup=warmup, iterations=iterations, repeats=repeats, scope="model_forward",
                  total_params=sum(p.numel() for p in model.parameters()),
                  trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    rows = []
    with torch.inference_mode():
        for batch in batch_sizes:
            image = torch.zeros(batch, 3, size, size, device=device)
            times = []
            with torch.autocast(device_type=device.type, enabled=precision == "amp"):
                for _ in range(warmup):
                    model(image)
                if cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                for _ in range(repeats):
                    start = time.perf_counter()
                    for _ in range(iterations):
                        model(image)
                    if cuda:
                        torch.cuda.synchronize(device)
                    times.append(1000 * (time.perf_counter() - start) / iterations)
            latency = statistics.mean(times)
            rows.append(dict(**common, batch_size=batch, latency_ms_per_batch=latency,
                             latency_ms_per_image=latency / batch, images_per_second=1000 * batch / latency,
                             latency_sd_ms_per_batch=float(np.std(times, ddof=1)) if repeats > 1 else None,
                             peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
                             peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if cuda else None))
            del image
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 64])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=["fp32", "amp"], default="fp32")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("results/tables/efficiency.csv"))
    args = p.parse_args()
    rows = [row for run in args.runs for row in measure(run, args.device, args.batch_sizes, args.warmup,
                                                        args.iterations, args.repeats, args.precision)]
    write_csv(args.out, rows)
    print(args.out)


if __name__ == "__main__":
    main()
