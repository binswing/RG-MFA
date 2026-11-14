"""Run metadata (plan section 9, minimum logging)."""


def collect_meta(cfg: dict) -> dict:
    """git commit (+ dirty flag), split manifest sha256, eval-suite version and fingerprint, seed,
    python / torch / torchvision / CUDA / cuDNN / Pillow / OpenCV versions, GPU name + VRAM,
    hostname, start time."""
    raise NotImplementedError
