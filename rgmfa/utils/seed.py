"""Seeding. Full cuDNN determinism is slow: seed everything, leave cudnn.benchmark off, and report
the spread across seeds instead of promising bit-exact reruns."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)                       # seeds CPU and every CUDA device
    os.environ["PYTHONHASHSEED"] = str(seed)      # inherited by spawned DataLoader workers (Windows)
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Derive numpy / random seeds from torch.initial_seed() so DataLoader workers don't repeat draws.
    Inside a worker, torch.initial_seed() = base_seed + worker_id, and base_seed changes every epoch."""
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)
