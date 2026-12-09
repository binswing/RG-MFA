"""Data pipeline (TV2): dataset contract, transforms, eval suite, train corruption, duplicate search.
Uses a tiny synthetic RESISC45-like folder in tmp_path, so it runs in CI without the real dataset."""
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from rgmfa.data import corruptions as C
from rgmfa.data.dataset import RESISC45, build_train_dataset, condition_datasets, fingerprint_probe
from rgmfa.data.splits import (build_manifest, estimate_jpeg_quality, find_exact_duplicates, find_near_duplicates,
                               inspect_image, pixel_mae, read_split, verify_data, write_exclusions, write_lines,
                               write_manifest, write_sha256sums)
from rgmfa.data.transforms import IMAGENET_MEAN, IMAGENET_STD, ImageTransform, build_train_transform

REPO = Path(__file__).resolve().parents[1]
SUITE = REPO / "configs/corruptions/eval_suite.yaml"
TRAIN_SEEN = REPO / "configs/corruptions/train_seen.yaml"
CLASSES = ["alpha", "beta", "gamma"]


@pytest.fixture
def mini(tmp_path):
    """3 classes x 6 JPEGs (256x256); per class 4 train / 1 val / 1 test."""
    rng = np.random.default_rng(0)
    root, splits = tmp_path / "imgs", tmp_path / "splits"
    ids = {"train": [], "val": [], "test": []}
    for c in CLASSES:
        (root / c).mkdir(parents=True)
        for k in range(1, 7):
            img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
            Image.fromarray(img).save(root / c / f"{c}_{k:03d}.jpg", quality=75)
            ids["train" if k <= 4 else "val" if k == 5 else "test"].append(f"{c}/{c}_{k:03d}.jpg")
    splits.mkdir()
    write_lines(splits / "classes.txt", CLASSES)
    for s, v in ids.items():
        write_lines(splits / f"{s}.txt", sorted(v))
    return root, splits


def identity(img, image_id):
    return img.copy()


def test_item_contract(mini):
    root, splits = mini
    ds = RESISC45(root, "val", splits)
    assert len(ds) == 3 and ds.classes == CLASSES
    item = ds[1]
    assert set(item) == {"image", "label", "image_id"}
    assert item["image"].shape == (3, 224, 224) and item["image"].dtype == torch.float32
    assert item["label"] == 1 and item["image_id"] == "beta/beta_005.jpg"
    assert torch.equal(ds[1]["image"], item["image"]), "eval items must be deterministic"


def test_dataloader_batches_have_evaluator_types(mini):
    root, splits = mini
    batch = next(iter(torch.utils.data.DataLoader(RESISC45(root, "train", splits), batch_size=5)))
    assert batch["image"].shape == (5, 3, 224, 224)
    assert batch["label"].dtype == torch.int64 and batch["label"].ndim == 1
    assert isinstance(batch["image_id"], list) and all(isinstance(i, str) for i in batch["image_id"])


def test_two_view_shares_geometry(mini):
    root, splits = mini
    t = ImageTransform(224, hflip=True, vflip=True, rot90=True)
    ds = RESISC45(root, "train", splits, transform=t, corruption=identity, two_view=True)
    torch.manual_seed(0)
    for i in range(len(ds)):
        item = ds[i]
        assert torch.equal(item["image"], item["image_aug"]), "both views must get the same flip/rotation"


def test_two_view_with_seen_corruption(mini):
    root, splits = mini
    ds = RESISC45(root, "train", splits, transform=build_train_transform({"augment": {"hflip": True}}),
                  corruption=C.RandomSeenCorruption(TRAIN_SEEN), two_view=True)
    item = ds[0]
    assert item["image_aug"].shape == item["image"].shape and not torch.equal(item["image"], item["image_aug"])


def test_argument_checks(mini):
    root, splits = mini
    with pytest.raises(ValueError):
        RESISC45(root, "train", splits, two_view=True)
    with pytest.raises(ValueError):
        RESISC45(root, "val", splits, fraction=0.5)
    with pytest.raises(ValueError):
        RESISC45(root, "holdout", splits)


def test_fraction_is_stratified(mini):
    root, splits = mini
    ds = RESISC45(root, "train", splits, fraction=0.5, seed=3)
    assert len(ds) == 6 and sorted(ds.labels) == [0, 0, 1, 1, 2, 2]


def test_dataset_pickles(mini):
    """Windows DataLoader workers use spawn: the dataset and everything it holds must pickle."""
    root, splits = mini
    ds = RESISC45(root, "train", splits, transform=build_train_transform({"augment": {"rot90": True}}),
                  corruption=C.RandomSeenCorruption(TRAIN_SEEN), two_view=True)
    clone = pickle.loads(pickle.dumps(ds))
    assert clone.image_ids == ds.image_ids
    pickle.dumps(C.EvalSuite(SUITE).corruption(C.EvalSuite(SUITE).conditions()[0]))


def test_normalisation_uses_imagenet_stats():
    t = ImageTransform(224)
    mean_img = np.broadcast_to(np.rint(np.array(IMAGENET_MEAN) * 255).astype(np.uint8), (224, 224, 3))
    out = t(mean_img)
    assert out.abs().max() < 0.01
    white = t(np.full((256, 256, 3), 255, np.uint8))
    assert torch.allclose(white[:, 0, 0], (1 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD))


def test_normalisation_is_exactly_invertible(img):
    """Every uint8 pixel survives normalise -> invert -> round, so the model sees all the information
    (scripts/check_pipeline.py relies on this to rebuild the clean view's pixels)."""
    from scripts.check_pipeline import denorm_uint8
    every_value = np.repeat(np.arange(256, dtype=np.uint8), 3).reshape(16, 16, 3)
    for x in (img, every_value):
        assert np.array_equal(denorm_uint8(ImageTransform(x.shape[0]).normalize(x)), x)


def test_train_augmentation_only_flips_and_rotates(img):
    """The train transform is the eval transform followed by one of the 8 flips/rotations: no crop, scale or colour change."""
    from scripts.check_pipeline import dihedral8
    plain, aug = ImageTransform(224), ImageTransform(224, hflip=True, vflip=True, rot90=True)
    e = plain.geometric(img)
    seen = set()
    for k in range(40):
        x = aug.geometric(img, rng=np.random.default_rng(k))
        match = [i for i, v in enumerate(dihedral8(e)) if np.array_equal(x, v)]
        assert match, f"draw {k} is not a flip/rotation of the eval pixels"
        seen.add(match[0])
    assert len(seen) == 8, "40 draws should reach all 8 flips/rotations"


def test_eval_transform_resizes_without_crop():
    img = np.zeros((256, 256, 3), np.uint8)
    img[:, :16] = 255                                       # a stripe that a 224 centre crop would remove
    x = ImageTransform(224).geometric(img)
    assert x.shape == (224, 224, 3) and x[:, :10].mean() > 200


def test_train_transform_is_reproducible_under_torch_seed(img):
    t = ImageTransform(224, hflip=True, vflip=True, rot90=True)
    torch.manual_seed(5)
    a = [t.geometric(img) for _ in range(6)]
    torch.manual_seed(5)
    b = [t.geometric(img) for _ in range(6)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert len({x.tobytes() for x in a}) > 1, "augmentation never changed the image"


def test_eval_suite_conditions_and_unseen_opt_in():
    s = C.EvalSuite(SUITE)
    seen, both = s.conditions(), s.conditions(("seen", "unseen"))
    assert {c.family for c in seen} == set(C.SEEN) and len(seen) == 9 and len(both) == 15
    assert [c.level_idx for c in seen[:3]] == [0, 1, 2]
    assert all(c.group == "unseen" for c in both if c.family in C.UNSEEN)


def test_fingerprint_is_stable_and_seed_sensitive(img):
    s = C.EvalSuite(SUITE)
    probe = [("a/a_001.jpg", img)]
    assert s.fingerprint(probe) == s.fingerprint(probe)
    other = C.EvalSuite({**yaml.safe_load(SUITE.read_text(encoding="utf-8")), "seed": s.seed + 1})
    assert other.fingerprint(probe) != s.fingerprint(probe)


def test_random_seen_corruption_reproducible_and_seen_only(img):
    rc = C.RandomSeenCorruption(TRAIN_SEEN)
    torch.manual_seed(1)
    a = [rc(img, "x") for _ in range(4)]
    torch.manual_seed(1)
    b = [rc(img, "x") for _ in range(4)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert all(x.shape == img.shape and x.dtype == np.uint8 for x in a)
    with pytest.raises(ValueError):
        C.RandomSeenCorruption({"families": {"motion_blur": {"kernel": [5, 15]}}})


def test_random_seen_corruption_samples_every_family_in_range():
    rc = C.RandomSeenCorruption(TRAIN_SEEN)
    rng = np.random.default_rng(0)
    draws = [rc.sample(rng) for _ in range(600)]
    assert {f for f, _ in draws} == set(C.SEEN)
    ranges = {name: (lo, hi) for name, _, lo, hi in rc.families}
    assert all(ranges[f][0] <= lv <= ranges[f][1] for f, lv in draws)
    assert all(isinstance(lv, int) for f, lv in draws if f == "jpeg")


def test_train_ranges_cover_the_seen_eval_levels():
    """train_seen.yaml moves with the suite: every seen eval level lies inside its family's training range,
    and both configs list the same seen families (protocol section 2)."""
    suite, rc = C.EvalSuite(SUITE), C.RandomSeenCorruption(TRAIN_SEEN)
    ranges = {name: (lo, hi) for name, _, lo, hi in rc.families}
    assert set(ranges) == {c.family for c in suite.conditions()} == set(C.SEEN)
    for cond in suite.conditions():
        lo, hi = ranges[cond.family]
        assert lo <= cond.level <= hi, f"{cond.family} L{cond.level_idx + 1}={cond.level} outside [{lo}, {hi}]"


def test_suite_levels_increase_in_severity():
    """levels are listed mildest first (L1 < L2 < L3); JPEG quality falls as severity rises."""
    for name, spec in C.EvalSuite(SUITE).families.items():
        lv = [float(x) for x in spec["levels"]]
        assert (lv == sorted(lv, reverse=True)) if name == "jpeg" else (lv == sorted(lv)), name
        assert len(set(lv)) == 3, name


def test_committed_corruption_tables_match_the_configs(tmp_path):
    """Editing a corruption yaml without rerunning the calibration and table scripts fails CI. Reads only the
    committed results/tables/ files, so no data is needed."""
    check = [sys.executable, str(REPO / "scripts/corruption_table.py"), "--check"]
    run = subprocess.run(check, cwd=REPO, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    # The check does catch a stale table.
    for suffix in (".csv", ".md", ".tex"):
        shutil.copy(REPO / f"results/tables/corruption_parameters{suffix}", tmp_path)
    tex = tmp_path / "corruption_parameters.tex"
    tex.write_text(tex.read_text(encoding="utf-8") + "% stale\n", encoding="utf-8")
    run = subprocess.run(check + ["--out", str(tmp_path / "corruption_parameters")], cwd=REPO,
                         capture_output=True, text=True)
    assert run.returncode != 0 and ".tex" in run.stdout + run.stderr
    # The unseen levels in the yaml are the ones calibrate_unseen.py selected.
    unseen = pd.read_csv(REPO / "results/tables/unseen_calibration.csv")
    for name, spec in C.EvalSuite(SUITE).families.items():
        if spec["group"] == "unseen":
            chosen = unseen[(unseen["family"] == name) & unseen["selected"].notna()].sort_values("selected")
            assert chosen["level"].tolist() == [float(v) for v in spec["levels"]], name


def test_motion_kernel_normalised_and_oriented():
    k0, k90 = C.motion_kernel(9, 0.0), C.motion_kernel(9, 90.0)
    assert k0.shape == (9, 9) and np.isclose(k0.sum(), 1) and np.isclose(k90.sum(), 1)
    assert np.isclose(k0[4].sum(), 1) and np.isclose(k90[:, 4].sum(), 1)


def test_condition_datasets_keys(mini, skip_fingerprint_check):
    root, splits = mini
    cfg = {"data": {"root": str(root), "splits_dir": str(splits)}}
    seen = condition_datasets(cfg, "val", SUITE)
    assert list(seen)[0] == ("clean", -1) and len(seen) == 10
    assert ("motion_blur", 0) not in seen
    both = condition_datasets(cfg, "val", SUITE, groups=("seen", "unseen"))
    assert len(both) == 16 and ("haze", 2) in both
    a, b = seen[("jpeg", 2)][0]["image"], seen[("jpeg", 2)][0]["image"]
    assert torch.equal(a, b) and not torch.equal(a, seen[("clean", -1)][0]["image"])


def test_condition_datasets_refuse_a_machine_with_another_fingerprint(mini):
    root, splits = mini
    cfg = {"data": {"root": str(root), "splits_dir": str(splits)}}
    spec = yaml.safe_load(SUITE.read_text(encoding="utf-8"))
    probe = fingerprint_probe(root, splits)
    assert [i for i, _ in probe] == read_split(splits, "val") and probe[0][1].shape == (224, 224, 3)
    fp = C.EvalSuite({**spec, "fingerprint": None}).verify(probe)        # before the freeze: just reported
    assert len(fp) == 64
    assert len(condition_datasets(cfg, "val", C.EvalSuite({**spec, "fingerprint": fp}))) == 10
    other = C.EvalSuite({**spec, "fingerprint": "0" * 64})
    with pytest.raises(C.FingerprintMismatch):
        condition_datasets(cfg, "val", other)
    assert len(condition_datasets(cfg, "val", other, check_fingerprint=False)) == 10


def test_pixel_libraries_are_pinned_to_the_lock():
    """Decoded/resized/corrupted bytes depend on Pillow and OpenCV: requirements.txt pins the lock's versions."""
    def pins(name):
        lines = (REPO / name).read_text(encoding="utf-8").splitlines()
        return dict(l.split("#")[0].strip().lower().split("==", 1) for l in lines if "==" in l.split("#")[0])
    req, lock = pins("requirements.txt"), pins("requirements-lock.txt")
    for package in ("pillow", "opencv-python-headless"):
        assert lock.get(package) and req.get(package) == lock[package], package


def test_build_train_dataset_from_config(mini):
    root, splits = mini
    cfg = {"data": {"root": str(root), "splits_dir": str(splits), "train_fraction": 0.5},
           "augment": {"hflip": True, "vflip": True, "rot90": True},
           "train": {"two_view": True, "corruption": str(TRAIN_SEEN)}}
    ds = build_train_dataset(cfg)
    assert ds.two_view and len(ds) == 6 and isinstance(ds.corruption, C.RandomSeenCorruption)
    b0 = build_train_dataset({**cfg, "train": {"two_view": False, "corruption": None}})
    assert not b0.two_view and b0.corruption is None


def test_inspect_image_and_jpeg_quality(tmp_path):
    p = tmp_path / "x.jpg"
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(p, quality=75)
    info = inspect_image(p)
    assert info["ok"] and info["jpeg_quality"] == 75 and len(info["phash"]) == 16
    with Image.open(p) as im:
        assert estimate_jpeg_quality(im) == 75
    (tmp_path / "bad.jpg").write_bytes(p.read_bytes()[:200])
    bad = inspect_image(tmp_path / "bad.jpg")
    assert not bad["ok"] and bad["error"]


def test_duplicate_search():
    m = pd.DataFrame({
        "image_id": ["a/1", "a/2", "a/3", "b/1"],
        "class": ["a", "a", "a", "b"],
        "split": ["train", "val", "train", "test"],
        "sha256": ["s1", "s1", "s3", "s4"],
        "phash": ["ffff000000000000", "ffff000000000001", "ffff000000000003", "0000ffffffffffff"],
    })
    near = find_near_duplicates(m, max_hamming=2)
    assert set(zip(near["a"], near["b"])) == {("a/1", "a/2"), ("a/2", "a/3")}       # cross-split only
    within = find_near_duplicates(m, max_hamming=2, cross_split_only=False)
    assert ("a/1", "a/3") in set(zip(within["a"], within["b"]))
    exact = find_exact_duplicates(m)
    assert list(zip(exact["a"], exact["b"])) == [("a/1", "a/2")]


def _scene(seed=0):
    """A structured, asymmetric 256x256 image (smooth blobs), so rotations change its pHash."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    img = np.asarray(Image.fromarray(small).resize((256, 256), Image.BICUBIC))
    img = img.copy()
    img[:60, :100] = 255                                              # break the symmetry
    return img


def test_rotated_copy_found_only_with_dihedral_search(tmp_path):
    a = _scene()
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(np.rot90(a).copy()).save(tmp_path / "b.png")
    Image.fromarray(_scene(1)).save(tmp_path / "c.png")
    infos = [inspect_image(tmp_path / f"{n}.png", dihedral_hashes=True) for n in "abc"]
    m = pd.DataFrame([{"image_id": f"k/{n}", "class": "k", "split": s, **i}
                      for n, s, i in zip("abc", ["train", "test", "val"], infos)])
    plain = find_near_duplicates(m, max_hamming=4)
    d8 = find_near_duplicates(m, max_hamming=4, dihedral_hashes=True)
    assert len(plain) == 0
    assert list(zip(d8["a"], d8["b"])) == [("k/a", "k/b")]
    mae, transform = pixel_mae(tmp_path / "a.png", tmp_path / "b.png")
    assert mae < 1 and transform in ("rot90", "rot270")


def _publish(root, splits):
    """What prepare_splits.py does after the lists exist: manifest + SHA256SUMS."""
    write_manifest(build_manifest(root, splits, workers=0), splits / "manifest.csv")
    names = ["classes.txt", "manifest.csv", "train.txt", "val.txt", "test.txt"]
    if (splits / "exclusions.csv").is_file():
        names.append("exclusions.csv")
    write_sha256sums(splits, names)


def test_exclusions_end_up_in_manifest_and_out_of_the_dataset(mini):
    root, splits = mini
    gone = "beta/beta_005.jpg"
    write_exclusions(pd.DataFrame([{"image_id": gone, "source_split": "val", "duplicate_of": "beta/beta_001.jpg",
                                    "duplicate_split": "train", "kind": "exact", "hamming": 0,
                                    "transform": "identity", "pixel_mae": "0.000"}]), splits / "exclusions.csv")
    write_lines(splits / "val.txt", [i for i in read_split(splits, "val") if i != gone])
    _publish(root, splits)
    manifest = pd.read_csv(splits / "manifest.csv")
    assert manifest.set_index("image_id").at[gone, "split"] == "excluded" and len(manifest) == 18
    ds = RESISC45(root, "val", splits)
    assert gone not in ds.image_ids and len(ds) == 2
    assert verify_data(root, splits, workers=2) == []


def test_tampered_split_file_or_image_is_detected(mini):
    root, splits = mini
    _publish(root, splits)
    assert verify_data(root, splits, workers=2) == []
    write_lines(splits / "val.txt", read_split(splits, "val")[:2])         # someone edits a list by hand
    with pytest.raises(ValueError, match="SHA256SUMS"):
        RESISC45(root, "val", splits)
    assert any("val.txt" in p for p in verify_data(root, splits, workers=2))
    img = root / "alpha" / "alpha_001.jpg"                               # someone re-saves an image
    Image.open(img).convert("RGB").save(img, quality=90)
    assert any("sha256 mismatch alpha/alpha_001.jpg" in p for p in verify_data(root, splits, workers=2))
