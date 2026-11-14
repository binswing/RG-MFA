"""Checklist 13.1: 45 classes, stable label mapping, disjoint splits. Skipped until splits exist."""
from collections import Counter
from pathlib import Path

import pytest

from rgmfa.data.splits import stratified_fraction

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"
needs_splits = pytest.mark.skipif(not (SPLITS / "train.txt").exists(), reason="run scripts/prepare_splits.py first")


def _read(name):
    return [l.strip() for l in (SPLITS / f"{name}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


@needs_splits
def test_split_sizes_and_disjoint():
    tr, va, te = _read("train"), _read("val"), _read("test")
    assert (len(tr), len(va), len(te)) == (18900, 6300, 6300)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))


@needs_splits
def test_45_classes_700_each():
    classes = _read("classes")
    assert len(classes) == 45 and classes == sorted(classes)
    counts = Counter(p.split("/")[0] for s in ("train", "val", "test") for p in _read(s))
    assert set(counts) == set(classes) and set(counts.values()) == {700}


@needs_splits
def test_committed_split_files_match_sha256sums():
    """Catches edits and CRLF conversion of the hashed split files (runs log sha256(manifest.csv))."""
    from rgmfa.data.splits import file_sha256
    lines = (SPLITS / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    for line in lines:
        digest, name = line.split("  ")
        assert file_sha256(SPLITS / name) == digest, f"{name} changed since prepare_splits.py"
        assert b"\r\n" not in (SPLITS / name).read_bytes()


@needs_splits
def test_manifest_matches_split_lists():
    import csv
    with open(SPLITS / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["image_id", "class", "split", "sha256", "phash"]
    assert {(r["image_id"], r["split"]) for r in rows} == {(i, s) for s in ("train", "val", "test") for i in _read(s)}


RAW = SPLITS.parent / "raw" / "NWPU-RESISC45"
needs_raw = pytest.mark.skipif(not (RAW / "airplane").is_dir() or not (SPLITS / "train.txt").exists(),
                               reason="RESISC45 images not downloaded")


@needs_raw
def test_real_dataset_items():
    from rgmfa.data.dataset import RESISC45, condition_datasets
    ds = RESISC45(RAW, "val", SPLITS)
    item = ds[0]
    assert len(ds) == 6300 and item["image"].shape == (3, 224, 224)
    assert ds.classes[item["label"]] == item["image_id"].split("/")[0]
    conds = condition_datasets({"data": {"root": str(RAW), "splits_dir": str(SPLITS)}}, "val")
    assert all(len(d) == 6300 for d in conds.values())


def test_stratified_fraction_is_seeded_balanced_and_nested():
    ids = [f"c{c}/img{i}" for c in range(3) for i in range(100)]
    labels = [c for c in range(3) for _ in range(100)]
    half = stratified_fraction(ids, labels, 0.5, seed=1)
    quarter = stratified_fraction(ids, labels, 0.25, seed=1)
    assert half == stratified_fraction(ids, labels, 0.5, seed=1)
    assert Counter(i.split("/")[0] for i in half) == {"c0": 50, "c1": 50, "c2": 50}
    assert set(quarter) <= set(half)
