"""Seeding. Full cuDNN determinism is slow: seed everything, leave cudnn.benchmark off, and report
the spread across seeds instead of promising bit-exact reruns."""


def seed_everything(seed: int) -> None:
    raise NotImplementedError


def worker_init_fn(worker_id: int) -> None:
    """Derive numpy / random seeds from torch.initial_seed() so DataLoader workers don't repeat draws."""
    raise NotImplementedError
