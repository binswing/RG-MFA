"""Split manifest + audit helpers.  Owner: TV2.

Split files: one line per image, relative path "<class>/<class>_<nnn>.jpg".
manifest.csv columns: image_id, class, split, sha256, phash
"""
from __future__ import annotations

from pathlib import Path


def build_manifest(root: str | Path, splits_dir: str | Path):
    """Read the split files, hash every image (sha256 + perceptual hash) -> DataFrame."""
    raise NotImplementedError


def find_near_duplicates(manifest, max_hamming: int = 4):
    """Pairs of images in DIFFERENT splits whose pHash distance <= max_hamming.
    How to handle them goes into docs/protocol.md BEFORE any test result is seen."""
    raise NotImplementedError


def stratified_fraction(image_ids: list[str], labels: list[int], fraction: float, seed: int) -> list[str]:
    """Keep `fraction` of each class (rounded), seeded. Nested: the 25% subset lies inside the 50% one."""
    raise NotImplementedError
