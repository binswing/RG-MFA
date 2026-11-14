"""YAML configs with `_base_` inheritance and CLI overrides such as "train.batch_size=16"."""
from __future__ import annotations


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    raise NotImplementedError
