"""Check a molab session before training (scripts/molab/README.md, cell 4). Read-only.

1. records the machine: GPU, VRAM, CPUs, RAM, free disk, Python, torch, CUDA, the pixel packages;
2. checks that this machine corrupts the probe images exactly as the team's laptops do (the suite v2
   fingerprint of docs/protocol.md §2); the yaml holds no fingerprint before the freeze, so the value is
   compared here;
3. runs a few ResNet-18 training steps under AMP on the GPU (the kernels work on this GPU) and reports
   the speed of the model alone, without data loading.

    python scripts/molab/check_env.py --root /tmp/rgmfa-data/NWPU-RESISC45

Exit code 1 if anything is wrong. Owner: TV3.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# docs/protocol.md §2: TV2's and TV3's laptops both give this value for eval suite v2.
EXPECTED_FINGERPRINT = "43fa43b7767436f15de96bd8454934173a42c57ca9e1068370ff588bacdcd332"


def ram_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        return None
    return None


def free_disk_gib(path: str) -> float | None:
    """Free space in GiB, or None when the sandbox reports a placeholder instead (molab said 8 EiB)."""
    free = shutil.disk_usage(path).free / 2**30
    return None if free > 2**20 else free          # above 1 PiB: not a real disk


def gpu_steps(steps: int = 30, batch: int = 64) -> float:
    """Images per second of ResNet-18 training steps under fp16 AMP (two-view batches of 2 x 32 like B2..P)."""
    import torch
    import torchvision

    model = torchvision.models.resnet18(num_classes=45).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(batch, 3, 224, 224, device="cuda")
    y = torch.randint(0, 45, (batch,), device="cuda")
    for i in range(steps + 5):
        if i == 5:                                      # the first steps include cuDNN's autotuning
            torch.cuda.synchronize()
            start = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    torch.cuda.synchronize()
    if not torch.isfinite(loss):
        raise RuntimeError("the loss is not finite")
    return steps * batch / (time.time() - start)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="/tmp/rgmfa-data/NWPU-RESISC45")
    p.add_argument("--splits-dir", default=str(REPO / "data/splits"))
    a = p.parse_args()
    problems = []

    import torch
    from rgmfa.utils.runlog import collect_meta

    meta = collect_meta()
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    free = free_disk_gib("/tmp" if Path("/tmp").is_dir() else ".")
    ram = ram_gib()
    print(f"GPU {meta.get('gpu')} ({meta.get('gpu_mem_total_gb')} GB, capability {meta.get('gpu_capability')}); "
          f"CPUs {cpus}; RAM {'unknown' if ram is None else f'{ram:.0f} GiB'}; "
          f"free disk {'unknown' if free is None else f'{free:.0f} GiB'}")
    print(f"Python {meta['python']}; torch {meta['torch']} (CUDA {meta['cuda']}, cuDNN {meta['cudnn']}); "
          f"torchvision {meta['torchvision']}; git {meta['git_commit']} (dirty: {meta['git_dirty']})")
    print(f"packages: {meta['packages']}")
    if meta["git_dirty"]:
        problems.append("the clone has changes outside runs/ and results/: every run would be marked dirty")

    from rgmfa.data.corruptions import EvalSuite
    from rgmfa.data.dataset import fingerprint_probe

    suite = EvalSuite(str(REPO / "configs/corruptions/eval_suite.yaml"))
    got = suite.verify(fingerprint_probe(a.root, a.splits_dir))
    expected = suite.expected_fingerprint or EXPECTED_FINGERPRINT
    if suite.version != 2 and not suite.expected_fingerprint:
        problems.append(f"eval suite v{suite.version}: this script only knows the v2 fingerprint; update it")
    elif got != expected:
        problems.append(f"suite fingerprint {got} differs from the team's {expected}: this machine does not "
                        "corrupt the images as the laptops do (Pillow/OpenCV/numpy versions)")
    else:
        print(f"suite v{suite.version} fingerprint matches the team's: {got[:8]}...{got[-8:]}")

    if not torch.cuda.is_available():
        problems.append("no CUDA GPU")
    else:
        try:
            print(f"ResNet-18 training steps under AMP, model only: {gpu_steps():.0f} images/s")
        except Exception as err:  # noqa: BLE001 - a kernel missing for this GPU shows up here
            problems.append(f"GPU training steps failed: {type(err).__name__}: {err}")

    if problems:
        print("PROBLEMS:\n" + "\n".join("  - " + x for x in problems))
        return 1
    print("check_env OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
