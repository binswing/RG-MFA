"""Deterministic corruptions (plan section 6).  Owner: TV2.

Contract
- apply(img, family, level, image_id, seed) takes and returns uint8 HxWx3 (224x224); labels never change.
- Randomness only through rng_for(...): the same (image_id, family, level, seed) gives the same image on
  every machine. Never use Python's hash() (salted per process) or the global numpy/torch RNG. CPU only.
- Levels live in configs/corruptions/eval_suite.yaml. Seen levels are calibrated on B0's val accuracy
  (scripts/calibrate_severity.py), unseen levels without a model, by matching the seen families' mean SSIM
  (scripts/calibrate_unseen.py); see docs/protocol.md section 2. RESISC45 files are already q~75 JPEGs,
  so JPEG qualities near 75 barely change them.
- The bytes also depend on library versions (Pillow decode/resize/JPEG, OpenCV blur, numpy noise), so
  requirements.txt pins Pillow and OpenCV, and EvalSuite.verify() compares this machine's output with the
  yaml fingerprint: condition_datasets() and scripts/verify_data.py refuse a machine that differs.

Implementation details (state them in the paper):
- gaussian_noise: float32, x/255 + sigma * N(0,1), clip to [0,1], round half to even (np.rint) to uint8.
- gaussian_blur:  OpenCV GaussianBlur, kernel 2*ceil(3*sigma)+1, BORDER_REFLECT_101 (= numpy "reflect").
- jpeg:           Pillow encode/decode, 4:2:0 chroma subsampling, optimize=False (libjpeg-turbo version in the run meta).
- motion_blur:    centred linear PSF of length `kernel` px, angle ~ U[0,180) from the per-image rng,
                  anti-aliased line kernel built in numpy, OpenCV filter2D in float32, BORDER_REFLECT_101.
- haze:           uniform veil I = (1 - opacity) * J + opacity * A, A = airlight (0.8 grey).
                  A uniform veil is mainly contrast loss (state it as a limitation). Kept for suite v2
                  (decision 2026-11-27): no spatially varying haze and no third unseen family.
Train time (RandomSeenCorruption) is random on purpose: it draws from the torch RNG, which the DataLoader
seeds per worker and per epoch, so runs are reproducible given the training seed.
"""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEEN = ("gaussian_noise", "gaussian_blur", "jpeg")
UNSEEN = ("motion_blur", "haze")
FINGERPRINT_PROBE_SIZE = 16     # val images in the fingerprint probe set; the yaml fingerprint depends on it


class FingerprintMismatch(RuntimeError):
    """This machine corrupts (or decodes/resizes) the probe images differently from the frozen suite."""


def rng_for(image_id: str, family: str, level, seed: int) -> np.random.Generator:
    key = f"{image_id}|{family}|{level}|{seed}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def torch_rng() -> np.random.Generator:
    """A fresh numpy Generator seeded from the torch global RNG (train-time augmentation only).
    In a DataLoader worker torch's seed is base_seed + worker_id and base_seed changes every epoch."""
    import torch
    return np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))


def _check(img: np.ndarray) -> np.ndarray:
    if not (isinstance(img, np.ndarray) and img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3):
        raise ValueError(f"expected uint8 HxWx3, got {getattr(img, 'dtype', type(img))} {getattr(img, 'shape', '')}")
    return np.ascontiguousarray(img)


def _to_uint8(x01: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(x01, 0.0, 1.0) * 255.0).astype(np.uint8)


def gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """x/255 + N(0, sigma^2), clamp to [0,1], round to uint8."""
    x = _check(img).astype(np.float32) / np.float32(255.0)
    x += rng.standard_normal(x.shape, dtype=np.float32) * np.float32(sigma)
    return _to_uint8(x)


def gaussian_blur(img: np.ndarray, sigma: float, rng=None) -> np.ndarray:
    """Kernel size 2*ceil(3*sigma)+1, reflect padding (state both in the paper)."""
    import cv2
    k = 2 * math.ceil(3 * float(sigma)) + 1
    return cv2.GaussianBlur(_check(img), (k, k), sigmaX=float(sigma), sigmaY=float(sigma),
                            borderType=cv2.BORDER_REFLECT_101)


def jpeg(img: np.ndarray, quality: int, rng=None) -> np.ndarray:
    """PIL JPEG encode/decode at `quality` (record the Pillow version)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(_check(img)).save(buf, format="JPEG", quality=int(round(quality)), subsampling=2, optimize=False)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.array(im.convert("RGB"))


def motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """Normalised, anti-aliased line PSF of `length` px through the kernel centre (odd size)."""
    size = int(length) | 1                                   # force odd so the line is centred
    c = (size - 1) / 2.0
    t = np.linspace(-(length - 1) / 2.0, (length - 1) / 2.0, 8 * size)
    a = math.radians(angle_deg)
    x, y = c + t * math.cos(a), c - t * math.sin(a)
    k = np.zeros((size, size), dtype=np.float64)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = np.clip(x0 + dx, 0, size - 1), np.clip(y0 + dy, 0, size - 1)
        np.add.at(k, (yi, xi), w)
    return k / k.sum()


def motion_blur(img: np.ndarray, kernel: int, rng: np.random.Generator) -> np.ndarray:
    """Line kernel of length `kernel`; angle drawn from rng (fixed per image)."""
    import cv2
    k = motion_kernel(int(kernel), float(rng.uniform(0.0, 180.0))).astype(np.float32)
    out = cv2.filter2D(_check(img).astype(np.float32), -1, k, borderType=cv2.BORDER_REFLECT_101)
    return np.rint(np.clip(out, 0.0, 255.0)).astype(np.uint8)


def haze(img: np.ndarray, opacity: float, rng=None, airlight=(0.8, 0.8, 0.8)) -> np.ndarray:
    """I = (1 - opacity) * J + opacity * A. A uniform veil is just contrast loss; a spatially varying
    opacity map (plasma fractal) looks more like real haze/cloud."""
    x = _check(img).astype(np.float32) / np.float32(255.0)
    t = np.float32(opacity)
    return _to_uint8((1 - t) * x + t * np.asarray(airlight, dtype=np.float32))


FAMILIES = {
    "gaussian_noise": gaussian_noise,
    "gaussian_blur": gaussian_blur,
    "jpeg": jpeg,
    "motion_blur": motion_blur,
    "haze": haze,
}


def apply(img: np.ndarray, family: str, level, image_id: str, seed: int) -> np.ndarray:
    if family not in FAMILIES:
        raise KeyError(f"unknown corruption family {family!r}; known: {sorted(FAMILIES)}")
    return FAMILIES[family](img, level, rng_for(image_id, family, level, seed))


# --------------------------------------------------------------------------- picklable callables
class FixedCorruption:
    """One eval condition as a dataset `corruption` callable: (img_uint8, image_id) -> img_uint8.
    Module-level class (not a lambda) so Windows DataLoader workers can pickle it."""

    def __init__(self, family: str, level, seed: int):
        if family not in FAMILIES:
            raise KeyError(f"unknown corruption family {family!r}")
        self.family, self.level, self.seed = family, level, int(seed)

    def __call__(self, img: np.ndarray, image_id: str) -> np.ndarray:
        return apply(img, self.family, self.level, image_id, self.seed)

    def __repr__(self) -> str:
        return f"FixedCorruption({self.family!r}, {self.level!r}, seed={self.seed})"


@dataclass(frozen=True)
class Condition:
    family: str
    group: str          # "seen" | "unseen"
    level_idx: int      # 0, 1, 2 (paper L1..L3 = level_idx + 1); clean is ("clean", -1) elsewhere
    level: float | int

    @property
    def key(self) -> tuple[str, int]:
        return (self.family, self.level_idx)


def _load_yaml(path_or_cfg) -> dict:
    if isinstance(path_or_cfg, dict):
        return path_or_cfg
    import yaml
    return yaml.safe_load(Path(path_or_cfg).read_text(encoding="utf-8-sig"))


class EvalSuite:
    """Loads configs/corruptions/eval_suite.yaml and iterates conditions (family, group, level_idx, level).
    fingerprint(probe_images) -> sha256 over the corrupted probe set (stored in the yaml)."""

    def __init__(self, path):
        cfg = _load_yaml(path)
        self.path = None if isinstance(path, dict) else str(path)
        self.version = cfg.get("version")
        self.seed = int(cfg["seed"])
        self.expected_fingerprint = cfg.get("fingerprint")
        self.families: dict = cfg["families"]
        for name, spec in self.families.items():
            if name not in FAMILIES:
                raise ValueError(f"eval suite family {name!r} is not implemented in corruptions.py")
            if spec.get("group") not in ("seen", "unseen") or len(spec.get("levels", [])) != 3:
                raise ValueError(f"{name}: needs group seen/unseen and exactly 3 levels")
            if (spec["group"] == "seen") != (name in SEEN):
                raise ValueError(f"{name}: group {spec['group']!r} disagrees with corruptions.SEEN/UNSEEN")

    def conditions(self, groups=("seen",)) -> list[Condition]:
        """Conditions in yaml order, levels in increasing severity. Default is seen only: unseen families
        must be requested explicitly, and only after the design freeze (protocol 4)."""
        if isinstance(groups, str):
            groups = (groups,)
        return [Condition(name, spec["group"], i, level)
                for name, spec in self.families.items() if spec["group"] in groups
                for i, level in enumerate(spec["levels"])]

    def corruption(self, cond: Condition) -> FixedCorruption:
        return FixedCorruption(cond.family, cond.level, self.seed)

    def fingerprint(self, probe: list[tuple[str, np.ndarray]]) -> str:
        """sha256 over (id, clean bytes) and (condition, id, corrupted bytes) for every condition of the
        suite (seen + unseen). `probe` = [(image_id, uint8 224x224x3)], e.g. from default_probe()."""
        h = hashlib.sha256(f"suite-v{self.version}|seed{self.seed}".encode())
        for image_id, img in probe:
            h.update(f"clean|{image_id}".encode())
            h.update(_check(img).tobytes())
        for cond in self.conditions(("seen", "unseen")):
            fn = self.corruption(cond)
            for image_id, img in probe:
                h.update(f"{cond.family}|{cond.level}|{image_id}".encode())
                h.update(fn(img, image_id).tobytes())
        return h.hexdigest()

    def verify(self, probe: list[tuple[str, np.ndarray]]) -> str:
        """This machine's fingerprint over `probe` (from dataset.fingerprint_probe). Raises FingerprintMismatch
        when the yaml holds a different one: Pillow/OpenCV/numpy versions change the decoded or corrupted
        bytes, so models evaluated here would not see the same images as everyone else's.
        Before the freeze the yaml has no fingerprint; the value is returned so machines can be compared."""
        got = self.fingerprint(probe)
        if self.expected_fingerprint and got != self.expected_fingerprint:
            raise FingerprintMismatch(
                f"suite v{self.version}: this machine's fingerprint {got} differs from the yaml's "
                f"{self.expected_fingerprint}. Install the pinned Pillow/OpenCV (requirements.txt) and rerun "
                f"scripts/verify_data.py; do not evaluate on this machine until they match.")
        return got


def default_probe_ids(val_ids: list[str], k: int = FINGERPRINT_PROBE_SIZE) -> list[str]:
    """The fingerprint probe set: k evenly spaced IDs of the sorted val list (one per ~3 classes)."""
    ids = sorted(val_ids)
    step = max(1, len(ids) // k)
    return ids[::step][:k]


class RandomSeenCorruption:
    """Train time: draws a seen family and a continuous severity from train_seen.yaml.
    Seeded through the DataLoader worker seed (see torch_rng); refuses unseen families."""

    def __init__(self, path):
        cfg = _load_yaml(path)
        self.families = []
        for name, spec in cfg["families"].items():
            if name not in SEEN:
                raise ValueError(f"{name!r} is not a seen family: unseen families must never be used in training")
            (param, (lo, hi)), = spec.items()
            if not lo <= hi:
                raise ValueError(f"{name}.{param}: range [{lo}, {hi}] is empty")
            self.families.append((name, param, float(lo), float(hi)))
        if not self.families:
            raise ValueError("train corruption config has no families")

    def sample(self, rng: np.random.Generator) -> tuple[str, float | int]:
        name, _, lo, hi = self.families[int(rng.integers(len(self.families)))]
        level = float(rng.uniform(lo, hi))
        return name, (int(round(level)) if name == "jpeg" else level)

    def __call__(self, img: np.ndarray, image_id: str) -> np.ndarray:
        rng = torch_rng()
        name, level = self.sample(rng)
        return FAMILIES[name](img, level, rng)
