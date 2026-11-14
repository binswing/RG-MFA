"""Shared fixtures. Nothing here needs the dataset, a GPU, or pretrained weights (CI runs on CPU)."""
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def img():
    """A deterministic 224x224 RGB uint8 image with some structure (blur/JPEG must visibly change it)."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 255, 224, dtype=np.float32)
    base = np.stack([np.add.outer(x, x) / 2, np.outer(np.ones(224), x), np.add.outer(x, -x) % 255], -1)
    return np.clip(base + rng.normal(0, 10, base.shape), 0, 255).astype(np.uint8)
