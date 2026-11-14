"""Checklist 13.1: 45 classes, stable label mapping, disjoint splits. Skipped until splits exist."""
import csv
from collections import Counter
from pathlib import Path

import pytest

from rgmfa.data.splits import stratified_fraction

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"
needs_splits = pytest.mark.skipif(not (SPLITS / "train.txt").exists(), reason="run scripts/prepare_splits.py first")
SOURCE_SIZES = {"train": 18900, "val": 6300, "test": 6300}       # TorchGeo / Neumann et al. lists


def _read(name):
    return [l.strip() for l in (SPLITS / f"{name}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]


def _exclusions():
    path = SPLITS / "exclusions.csv"
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@needs_splits
def test_split_sizes_and_disjoint():
    lists = {s: _read(s) for s in SOURCE_SIZES}
    excl = Counter(r["source_split"] for r in _exclusions())
    assert {s: len(v) for s, v in lists.items()} == {s: n - excl[s] for s, n in SOURCE_SIZES.items()}
    tr, va, te = map(set, lists.values())
    assert not (tr & va or tr & te or va & te)
    assert not {r["image_id"] for r in _exclusions()} & (tr | va | te), "excluded images must not be in any list"


@needs_splits
def test_exclusions_follow_the_rule():
    """Only val/test images are excluded, each has a duplicate in an earlier split (train < val < test)."""
    order = {"train": 0, "val": 1, "test": 2}
    for r in _exclusions():
        assert r["source_split"] in ("val", "test")
        assert order[r["duplicate_split"]] < order[r["source_split"]]
        assert r["image_id"].split("/")[0] == r["duplicate_of"].split("/")[0], "duplicates with different labels"


@needs_splits
def test_45_classes_700_each():
    classes = _read("classes")
    assert len(classes) == 45 and classes == sorted(classes)
    ids = [p for s in ("train", "val", "test") for p in _read(s)] + [r["image_id"] for r in _exclusions()]
    counts = Counter(p.split("/")[0] for p in ids)
    assert set(counts) == set(classes) and set(counts.values()) == {700}


@needs_splits
def test_committed_split_files_match_sha256sums():
    """Catches edits and CRLF conversion of the hashed split files (runs log sha256(manifest.csv))."""
    from rgmfa.data.splits import file_sha256
    lines = (SPLITS / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    names = {line.split("  ")[1] for line in lines}
    assert {"classes.txt", "manifest.csv", "train.txt", "val.txt", "test.txt"} <= names
    assert ("exclusions.csv" in names) == (SPLITS / "exclusions.csv").is_file()
    for line in lines:
        digest, name = line.split("  ")
        assert file_sha256(SPLITS / name) == digest, f"{name} changed since prepare_splits.py"
        assert b"\r\n" not in (SPLITS / name).read_bytes()


@needs_splits
def test_manifest_matches_split_lists():
    with open(SPLITS / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["image_id", "class", "split", "sha256", "phash"]
    expected = {(i, s) for s in ("train", "val", "test") for i in _read(s)}
    expected |= {(r["image_id"], "excluded") for r in _exclusions()}
    assert {(r["image_id"], r["split"]) for r in rows} == expected
    assert len(rows) == 31500


RAW = SPLITS.parent / "raw" / "NWPU-RESISC45"
needs_raw = pytest.mark.skipif(not (RAW / "airplane").is_dir() or not (SPLITS / "train.txt").exists(),
                               reason="RESISC45 images not downloaded")


@needs_raw
def test_real_dataset_items():
    from rgmfa.data.dataset import RESISC45, condition_datasets
    ds = RESISC45(RAW, "val", SPLITS)
    item = ds[0]
    assert len(ds) == len(_read("val")) and item["image"].shape == (3, 224, 224)
    assert ds.classes[item["label"]] == item["image_id"].split("/")[0]
    conds = condition_datasets({"data": {"root": str(RAW), "splits_dir": str(SPLITS)}}, "val")
    assert all(len(d) == len(ds) for d in conds.values())
    excluded = {r["image_id"] for r in _exclusions()}
    assert not excluded & set(ds.image_ids)


def test_stratified_fraction_is_seeded_balanced_and_nested():
    ids = [f"c{c}/img{i}" for c in range(3) for i in range(100)]
    labels = [c for c in range(3) for _ in range(100)]
    half = stratified_fraction(ids, labels, 0.5, seed=1)
    quarter = stratified_fraction(ids, labels, 0.25, seed=1)
    assert half == stratified_fraction(ids, labels, 0.5, seed=1)
    assert Counter(i.split("/")[0] for i in half) == {"c0": 50, "c1": 50, "c2": 50}
    assert set(quarter) <= set(half)
