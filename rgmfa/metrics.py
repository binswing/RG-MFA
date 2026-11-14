"""Metrics (plan section 8).  Owner: TV4.
Don't call anything "mCE": that name means the ImageNet-C definition (errors normalised by AlexNet)."""
from __future__ import annotations


def accuracy(pred, target) -> float:
    raise NotImplementedError


def macro_f1(pred, target, num_classes: int = 45) -> float:
    raise NotImplementedError


def confusion(pred, target, num_classes: int = 45):
    raise NotImplementedError


def mean_over_conditions(acc: dict, families: tuple[str, ...]) -> float:
    """acc maps (family, level_idx) -> accuracy. Plain mean over every listed family x level,
    each condition weighted equally. Call it separately for seen, unseen and all families."""
    raise NotImplementedError


def worst_condition(acc: dict) -> tuple[tuple, float]:
    raise NotImplementedError
