"""RESISC45 dataset driven by the committed split files.  Owner: TV2.

Interface (plan 10.2), one item =
    {"image": FloatTensor[3,224,224] (normalised), "label": int in [0, 45), "image_id": str}
with two_view=True also "image_aug" (the corrupted view of the same image).
Class order comes from data/splits/classes.txt and is identical for every split.

Builders for the other modules:
    build_train_dataset(cfg)                     -> RESISC45 for the trainer (TV3), wired from the config
    condition_datasets(cfg_or_root, split, suite) -> {("clean", -1): ds, (family, level_idx): ds, ...}
                                                    for evaluator.evaluate_model (TV4); seen only by default;
                                                    refuses a machine whose suite fingerprint differs
    fingerprint_probe(root, splits_dir)          -> the probe images the suite fingerprint is computed on
"""
from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset

from rgmfa.data.corruptions import FINGERPRINT_PROBE_SIZE, EvalSuite, RandomSeenCorruption, default_probe_ids
from rgmfa.data.splits import check_split_files, class_of, load_classes, read_split, stratified_fraction
from rgmfa.data.transforms import build_eval_transform, build_train_transform

REPO = Path(__file__).resolve().parents[2]


def resolve_path(p: str | Path) -> Path:
    """Absolute paths and paths that exist relative to the CWD are used as is; otherwise relative to the repo."""
    p = Path(p)
    return p if p.is_absolute() or p.exists() else REPO / p


class RESISC45(Dataset):
    def __init__(self, root: str | Path, split: str, splits_dir: str | Path = "data/splits",
                 transform=None, corruption=None, two_view: bool = False,
                 fraction: float = 1.0, seed: int = 0):
        """
        split:      "train" | "val" | "test"
        transform:  rgmfa.data.transforms.ImageTransform (default: eval transform, 224, no augmentation)
        corruption: callable(img_uint8 HxWx3, image_id) -> img_uint8, applied AFTER resize and
                    BEFORE normalisation. Eval: one fixed (family, level) of the frozen suite.
        two_view:   item gets "image" (clean) and "image_aug" (corruption of the same, identically
                    flipped/rotated image). Requires `corruption`.
        fraction:   < 1.0 only for train (data-scarcity runs): stratified, seeded, nested subsets.
        seed:       subset seed for `fraction` (keep it fixed across training seeds).
        """
        self.root, self.splits_dir, self.split = resolve_path(root), resolve_path(splits_dir), split
        check_split_files(self.splits_dir, ["classes.txt", f"{split}.txt"])   # same lists on every machine
        self.classes = load_classes(self.splits_dir)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        ids = read_split(self.splits_dir, split)
        unknown = sorted({class_of(i) for i in ids} - set(self.class_to_idx))
        if unknown:
            raise ValueError(f"{split}.txt has classes missing from classes.txt: {unknown[:5]}")
        labels = [self.class_to_idx[class_of(i)] for i in ids]
        if fraction != 1.0:
            if split != "train":
                raise ValueError("fraction < 1 is only for the train split; val/test always stay complete")
            keep = set(stratified_fraction(ids, labels, fraction, seed))
            ids, labels = zip(*[(i, y) for i, y in zip(ids, labels) if i in keep])
        if two_view and corruption is None:
            raise ValueError("two_view=True needs a corruption for the second view")
        self.image_ids, self.labels = list(ids), list(labels)
        self.transform = transform if transform is not None else build_eval_transform({})
        self.corruption, self.two_view = corruption, two_view

    @property
    def targets(self) -> list[int]:
        return self.labels

    def __len__(self) -> int:
        return len(self.image_ids)

    def load_image(self, image_id: str):
        from PIL import Image
        with Image.open(self.root / image_id) as im:
            return im.convert("RGB")                 # convert() forces the decode before the file closes

    def __getitem__(self, idx: int) -> dict:
        image_id = self.image_ids[idx]
        x = self.transform.geometric(self.load_image(image_id))
        item = {"label": self.labels[idx], "image_id": image_id}
        if self.two_view:
            item["image"] = self.transform.normalize(x)
            item["image_aug"] = self.transform.normalize(self.corruption(x, image_id))
        else:
            if self.corruption is not None:
                x = self.corruption(x, image_id)
            item["image"] = self.transform.normalize(x)
        return item

    def __repr__(self) -> str:
        return (f"RESISC45(split={self.split!r}, n={len(self)}, two_view={self.two_view}, "
                f"corruption={self.corruption!r}, transform={self.transform!r})")


def build_train_dataset(cfg: dict) -> RESISC45:
    """Train split from a merged config: augment.*, train.{two_view, corruption}, data.{train_fraction, subset_seed}."""
    d, t = cfg.get("data", {}), cfg.get("train", {})
    corruption = t.get("corruption")
    if corruption == "augmix":
        raise NotImplementedError("AugMix (X_augmix) is a level-3 optional baseline and not implemented yet")
    corruption = RandomSeenCorruption(resolve_path(corruption)) if corruption else None
    return RESISC45(d.get("root", "data/raw/NWPU-RESISC45"), "train", d.get("splits_dir", "data/splits"),
                    transform=build_train_transform(cfg), corruption=corruption,
                    two_view=bool(t.get("two_view", False)),
                    fraction=float(d.get("train_fraction", 1.0)), seed=int(d.get("subset_seed", 0)))


def fingerprint_probe(root: str | Path, splits_dir: str | Path = "data/splits",
                      k: int = FINGERPRINT_PROBE_SIZE) -> list:
    """[(image_id, uint8 224x224x3)] for k evenly spaced val images, decoded and resized exactly as for
    evaluation. The only probe set for EvalSuite.fingerprint/verify, so every caller hashes the same pixels."""
    from PIL import Image

    root, splits_dir = resolve_path(root), resolve_path(splits_dir)
    t = build_eval_transform({})
    probe = []
    for image_id in default_probe_ids(read_split(splits_dir, "val"), k):
        with Image.open(root / image_id) as im:                 # same decode as RESISC45.load_image
            probe.append((image_id, t.geometric(im.convert("RGB"))))
    return probe


def condition_datasets(cfg: dict, split: str, suite: EvalSuite | str | None = None,
                       groups=("seen",), check_fingerprint: bool = True) -> dict[tuple[str, int], RESISC45]:
    """{("clean", -1): clean ds, (family, level_idx): corrupted ds, ...} in suite order, for evaluate_model.
    groups=("seen",) by default; pass ("seen", "unseen") only after the design freeze.
    Once the yaml holds a fingerprint (design freeze), this machine must reproduce it, otherwise
    FingerprintMismatch is raised before any image is scored. check_fingerprint=False is for debugging only."""
    d = cfg.get("data", {})
    if suite is None:
        suite = cfg.get("eval", {}).get("suite", "configs/corruptions/eval_suite.yaml")
    if not isinstance(suite, EvalSuite):
        suite = EvalSuite(resolve_path(suite))
    root, splits_dir = d.get("root", "data/raw/NWPU-RESISC45"), d.get("splits_dir", "data/splits")
    if check_fingerprint and suite.expected_fingerprint:
        suite.verify(fingerprint_probe(root, splits_dir))
    transform = build_eval_transform(cfg)
    out = {("clean", -1): RESISC45(root, split, splits_dir, transform=transform)}
    for cond in suite.conditions(groups):
        out[cond.key] = RESISC45(root, split, splits_dir, transform=transform, corruption=suite.corruption(cond))
    return out
