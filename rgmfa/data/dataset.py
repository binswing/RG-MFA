"""RESISC45 dataset driven by the committed split files.  Owner: TV2.

Interface (plan 10.2), one item =
    {"image": FloatTensor[3,224,224] (normalised), "label": int in [0, 45), "image_id": str}
with two_view=True also "image_aug" (the corrupted view of the same image).
Class order comes from data/splits/classes.txt and is identical for every split.
"""
from __future__ import annotations

from pathlib import Path

from torch.utils.data import Dataset


class RESISC45(Dataset):
    def __init__(self, root: str | Path, split: str, splits_dir: str | Path = "data/splits",
                 transform=None, corruption=None, two_view: bool = False,
                 fraction: float = 1.0, seed: int = 0):
        """
        split:      "train" | "val" | "test"
        corruption: callable(img_uint8 HxWx3, image_id) -> img_uint8, applied AFTER resize and
                    BEFORE normalisation. Eval: one fixed (family, level) of the frozen suite.
        fraction:   < 1.0 only for train (data-scarcity runs): stratified, seeded, nested subsets.
        """
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int) -> dict:
        raise NotImplementedError
