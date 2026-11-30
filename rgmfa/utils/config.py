"""YAML configs with `_base_` inheritance and CLI overrides such as "train.batch_size=16"."""
from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml

_EXPONENT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def _merge(base: dict, child: dict) -> dict:
    """Recursive dict merge; child values win, nested dicts are merged key by key."""
    out = copy.deepcopy(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"_base_ cycle: {' -> '.join(map(str, (*seen, path)))}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: a config must be a mapping")
    base = cfg.pop("_base_", None)
    if base is None:
        return cfg
    return _merge(_load((path.parent / base), (*seen, path)), cfg)


def apply_override(cfg: dict, item: str) -> None:
    """'a.b.c=value' -> cfg["a"]["b"]["c"] = yaml.safe_load(value), so 16 is an int, 1e-4 a float,
    null None and [1, 2] a list. The key must already exist (catches typos such as train.batchsize)."""
    if "=" not in item:
        raise ValueError(f"override {item!r} must look like section.key=value")
    dotted, raw = item.split("=", 1)
    keys = dotted.strip().split(".")
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            raise KeyError(f"override {dotted!r}: unknown section {key!r}")
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"override {dotted!r}: unknown key {keys[-1]!r} (known: {sorted(node)})")
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _EXPONENT.fullmatch(raw.strip()):
        value = float(raw)                       # PyYAML reads "1e-4" (no dot) as a string
    node[keys[-1]] = value


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    """Resolved config: `_base_` chain merged (paths relative to the file), then overrides applied."""
    cfg = _load(Path(path))
    for item in overrides or []:
        apply_override(cfg, item)
    return cfg


_UNSET = object()


def config_changes(old: dict, new: dict, ignore=()) -> list[str]:
    """"section.key: old -> new" for every setting that differs between two resolved configs, sorted by key.

    A key missing on one side shows as "(unset)". `ignore` holds key paths as tuples, e.g. ("data", "root"),
    and leaves out everything below them."""
    ignore, out = {tuple(path) for path in ignore}, []

    def show(value):
        return "(unset)" if value is _UNSET else repr(value)

    def walk(a, b, path):
        if path in ignore:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b), key=str):
                walk(a.get(key, _UNSET), b.get(key, _UNSET), (*path, key))
        elif a is _UNSET or b is _UNSET or a != b:
            out.append(f"{'.'.join(map(str, path))}: {show(a)} -> {show(b)}")

    walk(old, new, ())
    return out
