"""Deterministic corruptions (plan section 6).  Owner: TV2.

Contract
- apply(img, family, level, image_id, seed) takes and returns uint8 HxWx3 (224x224); labels never change.
- Randomness only through rng_for(...): the same (image_id, family, level, seed) gives the same image on
  every machine. Never use Python's hash() (salted per process) or the global numpy/torch RNG. CPU only.
- RESISC45 files are already JPEGs: check that JPEG level 1 (q=80) really degrades them.
  scripts/preview_corruptions.py reports PSNR/SSIM per family x level so levels are comparable.
"""
from __future__ import annotations

import hashlib

import numpy as np

SEEN = ("gaussian_noise", "gaussian_blur", "jpeg")
UNSEEN = ("motion_blur", "haze")


def rng_for(image_id: str, family: str, level, seed: int) -> np.random.Generator:
    key = f"{image_id}|{family}|{level}|{seed}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """x/255 + N(0, sigma^2), clamp to [0,1], round to uint8."""
    raise NotImplementedError


def gaussian_blur(img: np.ndarray, sigma: float, rng=None) -> np.ndarray:
    """Kernel size 2*ceil(3*sigma)+1, reflect padding (state both in the paper)."""
    raise NotImplementedError


def jpeg(img: np.ndarray, quality: int, rng=None) -> np.ndarray:
    """PIL JPEG encode/decode at `quality` (record the Pillow version)."""
    raise NotImplementedError


def motion_blur(img: np.ndarray, kernel: int, rng: np.random.Generator) -> np.ndarray:
    """Line kernel of length `kernel`; angle drawn from rng (fixed per image)."""
    raise NotImplementedError


def haze(img: np.ndarray, opacity: float, rng=None, airlight=(0.8, 0.8, 0.8)) -> np.ndarray:
    """I = (1 - opacity) * J + opacity * A. A uniform veil is just contrast loss; a spatially varying
    opacity map (plasma fractal) looks more like real haze/cloud."""
    raise NotImplementedError


FAMILIES = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "jpeg": jpeg,
    "motion_blur": motion_blur,
    "haze": haze,
}


def apply(img: np.ndarray, family: str, level, image_id: str, seed: int) -> np.ndarray:
    return FAMILIES[family](img, level, rng_for(image_id, family, level, seed))


class EvalSuite:
    """Loads configs/corruptions/eval_suite.yaml and iterates conditions (family, group, level_idx, level).
    fingerprint(probe_images) -> sha256 over the corrupted probe set (stored in the yaml)."""

    def __init__(self, path: str):
        raise NotImplementedError


class RandomSeenCorruption:
    """Train time: draws a seen family and a continuous severity from train_seen.yaml.
    Seeded through the DataLoader worker seed (rgmfa.utils.seed.worker_init_fn)."""

    def __init__(self, path: str):
        raise NotImplementedError

    def __call__(self, img: np.ndarray, image_id: str) -> np.ndarray:
        raise NotImplementedError
