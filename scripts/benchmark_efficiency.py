"""Measure model-only forward passes from trained checkpoints on one machine.

Every repeat times all models, starting from a different model each time. A change in clock speed or background load
then reaches every model, instead of looking like a difference between models.
"""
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


def _driver():
    if not shutil.which("nvidia-smi"):
        return None
    query = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, check=False)
    return next(iter(query.stdout.splitlines()), None)


def _forward(model, image, passes, precision):
    """Milliseconds per forward pass over `passes` consecutive ones."""
    cuda = image.device.type == "cuda"
    with torch.autocast(device_type=image.device.type, enabled=precision == "amp"):
        if cuda:
            torch.cuda.synchronize(image.device)
        start = time.perf_counter()
        for _ in range(passes):
            model(image)
        if cuda:
            torch.cuda.synchronize(image.device)
    return 1000 * (time.perf_counter() - start) / passes


def _peak_memory(model, image, precision):
    """Peak CUDA memory of one model's forward pass, in GiB; the other models must be off the device."""
    _forward(model, image, 1, precision)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(image.device)
    _forward(model, image, 1, precision)
    return dict(peak_allocated_gib=torch.cuda.max_memory_allocated(image.device) / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved(image.device) / 2**30)


def measure(runs, device, batch_sizes, warmup=50, iterations=50, repeats=21, precision="fp32"):
    """One row per run and batch size. `warmup` and `iterations` are forward passes per model and repeat."""
    device = torch.device(device)
    cuda = device.type == "cuda"
    if precision == "amp" and not cuda:
        raise ValueError("AMP benchmark requires a CUDA device (float16)")
    if min(*batch_sizes, iterations, repeats) < 1 or warmup < 0:
        raise ValueError("Batch sizes, iterations and repeats must be positive and warmup nonnegative")
    models, common = [], []
    for run in runs:
        path = Path(run) / "best.pt"
        model, cfg = load_checkpoint(path, torch.device("cpu"))
        models.append(model)
        common.append(dict(
            run_id=path.parent.name, model_id=cfg["name"], checkpoint_sha256=file_sha256(path),
            device=torch.cuda.get_device_name(device) if cuda else (platform.processor() or platform.machine()),
            torch_version=str(torch.__version__), cuda_version=torch.version.cuda, driver=_driver() if cuda else None,
            threads=torch.get_num_threads(), dtype=precision, image_size=cfg.get("data", {}).get("image_size", 224),
            warmup=warmup, iterations=iterations, repeats=repeats, scope="model_forward",
            total_params=sum(p.numel() for p in model.parameters()),
            trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    if len({c["image_size"] for c in common}) != 1:
        raise ValueError("Benchmark models with one image size")
    rows = []
    with torch.inference_mode():
        for batch in batch_sizes:
            size = common[0]["image_size"]
            image = torch.zeros(batch, 3, size, size, device=device)
            memory = [dict(peak_allocated_gib=None, peak_reserved_gib=None) for _ in models]
            if cuda:
                for i, model in enumerate(models):
                    memory[i] = _peak_memory(model.to(device), image, precision)
                    model.to("cpu")
            for model in models:
                model.to(device)
                if warmup:
                    _forward(model, image, warmup, precision)
            times = [[] for _ in models]
            for repeat in range(repeats):
                for i in range(len(models)):
                    i = (i + repeat) % len(models)
                    times[i].append(_forward(models[i], image, iterations, precision))
            for model in models:
                model.to("cpu")
            for base, peak, sample in zip(common, memory, times):
                latency = statistics.median(sample)
                rows.append(dict(**base, batch_size=batch, latency_ms_per_batch=latency,
                                 latency_ms_per_image=latency / batch, images_per_second=1000 * batch / latency,
                                 latency_sd_ms_per_batch=float(np.std(sample, ddof=1)) if repeats > 1 else None,
                                 **peak))
            del image
    return sorted(rows, key=lambda row: [c["run_id"] for c in common].index(row["run_id"]))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", nargs="+", required=True, type=Path)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 64])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--precision", choices=["fp32", "amp"], default="fp32")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--repeats", type=int, default=21)
    p.add_argument("--out", type=Path, default=Path("results/tables/efficiency.csv"))
    args = p.parse_args()
    write_csv(args.out, measure(args.runs, args.device, args.batch_sizes, args.warmup, args.iterations, args.repeats,
                                args.precision))
    print(args.out)


if __name__ == "__main__":
    main()
