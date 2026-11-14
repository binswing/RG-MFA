"""Train/eval transforms.  Owner: TV2.

Order (plan section 6, made explicit):
    decode uint8 -> resize 256->224 -> [train: flips / rot90] -> [corruption, uint8 in/out]
    -> float -> ImageNet normalise.
No lambdas: Windows DataLoader workers pickle the transform.

An ImageTransform has two halves so that the dataset can put the corruption in the middle and give the
clean and corrupted views the SAME geometry:
    x = t.geometric(pil_or_uint8)   # uint8 224x224x3 (resized; flipped/rotated when training)
    t.normalize(x)                  # FloatTensor[3,224,224]
Resize: Pillow BILINEAR, which is antialiased when downscaling (same as torchvision Resize on PIL input).
"""
from __future__ import annotations

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageTransform:
    def __init__(self, size: int = 224, hflip: bool = False, vflip: bool = False, rot90: bool = False):
        self.size, self.hflip, self.vflip, self.rot90 = int(size), bool(hflip), bool(vflip), bool(rot90)

    @property
    def augments(self) -> bool:
        return self.hflip or self.vflip or self.rot90

    def geometric(self, img, rng: np.random.Generator | None = None) -> np.ndarray:
        """PIL image or uint8 HxWx3 -> uint8 size x size x 3 (contiguous, writable)."""
        from PIL import Image

        pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img, dtype=np.uint8))
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        if pil.size != (self.size, self.size):
            pil = pil.resize((self.size, self.size), Image.BILINEAR)
        x = np.array(pil, dtype=np.uint8)
        if self.augments:
            if rng is None:
                from rgmfa.data.corruptions import torch_rng
                rng = torch_rng()
            if self.hflip and rng.random() < 0.5:
                x = x[:, ::-1]
            if self.vflip and rng.random() < 0.5:
                x = x[::-1]
            if self.rot90:
                x = np.rot90(x, int(rng.integers(4)))
            x = np.ascontiguousarray(x)
        return x

    def normalize(self, img: np.ndarray):
        """uint8 HxWx3 -> FloatTensor[3,H,W], ImageNet mean/std (fixed, nothing fit on data)."""
        import torch

        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
        mean = torch.tensor(IMAGENET_MEAN, dtype=t.dtype).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=t.dtype).view(3, 1, 1)
        return t.sub_(mean).div_(std)

    def __call__(self, img, rng: np.random.Generator | None = None):
        return self.normalize(self.geometric(img, rng))

    def __repr__(self) -> str:
        return f"ImageTransform(size={self.size}, hflip={self.hflip}, vflip={self.vflip}, rot90={self.rot90})"


def _check_data_cfg(cfg: dict) -> int:
    d = (cfg or {}).get("data", {}) or {}
    if d.get("resize_policy", "resize") != "resize":
        raise ValueError(f"unsupported resize_policy {d['resize_policy']!r} (only 'resize')")
    if d.get("normalize", "imagenet") != "imagenet":
        raise ValueError(f"unsupported normalize {d['normalize']!r} (only 'imagenet')")
    return int(d.get("image_size", 224))


def build_train_transform(cfg: dict) -> ImageTransform:
    a = (cfg or {}).get("augment", {}) or {}
    return ImageTransform(_check_data_cfg(cfg), hflip=a.get("hflip", False),
                          vflip=a.get("vflip", False), rot90=a.get("rot90", False))


def build_eval_transform(cfg: dict) -> ImageTransform:
    return ImageTransform(_check_data_cfg(cfg))
