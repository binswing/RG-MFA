"""Run metadata (plan section 9, minimum logging)."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import torch
import torchvision

from rgmfa.data.splits import text_sha256

REPO = Path(__file__).resolve().parents[2]
_PACKAGES = ("numpy", "pillow", "opencv-python-headless", "scikit-learn", "scikit-image", "pyyaml")
OUTPUT_DIRS = ("runs", "results")  # written by runs and reports, not code


def _git(*args: str, cwd: Path = REPO) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_dirty(repo: Path = REPO) -> bool | None:
    """True if any file outside OUTPUT_DIRS differs from HEAD (new untracked code counts). Without the
    exclusion, a run's own new folder would mark its evaluation, and every later run, as dirty."""
    status = _git("status", "--porcelain", "--", ".", *(f":(exclude){d}" for d in OUTPUT_DIRS), cwd=repo)
    return None if status is None else bool(status)


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"gpu": None}
    p = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return {
        "gpu": p.name,
        "gpu_mem_total_gb": round(total / 2**30, 2),
        "gpu_mem_free_gb": round(free / 2**30, 2),
        "gpu_capability": f"{p.major}.{p.minor}",
        "gpu_count": torch.cuda.device_count(),
    }


def collect_meta(cfg: dict | None = None) -> dict:
    """git commit (+ dirty flag), split manifest sha256, eval-suite version/fingerprint/sha256, training-corruption
    config version/sha256, library versions, GPU name + VRAM, start time. Config hashes use LF line endings
    (text_sha256), so they agree across OSes. Missing pieces (no git, no splits yet) are recorded as None."""
    meta = {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": git_dirty(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        **gpu_info(),
        "packages": {},
    }
    for name in _PACKAGES:
        try:
            meta["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            meta["packages"][name] = None

    if cfg:
        splits_dir = REPO / cfg.get("data", {}).get("splits_dir", "data/splits")
        meta["split_manifest_sha256"] = _sha256(splits_dir / "manifest.csv")
        import yaml
        suite = cfg.get("eval", {}).get("suite")
        if suite and (REPO / suite).is_file():
            s = yaml.safe_load((REPO / suite).read_text(encoding="utf-8"))
            meta["eval_suite"] = {"path": suite, "version": s.get("version"), "fingerprint": s.get("fingerprint"),
                                  "sha256": text_sha256(REPO / suite)}
        corruption = cfg.get("train", {}).get("corruption")
        if corruption and corruption != "augmix" and (REPO / corruption).is_file():
            c = yaml.safe_load((REPO / corruption).read_text(encoding="utf-8")) or {}
            meta["train_corruption"] = {"path": corruption, "version": c.get("version"),
                                        "sha256": text_sha256(REPO / corruption)}
    return meta
