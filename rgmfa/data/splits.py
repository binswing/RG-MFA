"""Split lists, manifest and audit helpers.  Owner: TV2.

Image ID = relative path "<class>/<class>_<nnn>.jpg" (forward slashes), unique over the dataset.
data/splits/{train,val,test}.txt: one ID per line, sorted, UTF-8, LF, trailing newline.
data/splits/classes.txt: the 45 class folder names, sorted; line index = label.
manifest.csv columns: image_id, class, split, sha256 (file bytes), phash (64-bit DCT hash, hex).

Every text file is written with LF line endings so its SHA256 is the same on every OS
(.gitattributes keeps it that way on checkout).
"""
from __future__ import annotations

import csv
import hashlib
import io
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
MANIFEST_COLUMNS = ("image_id", "class", "split", "sha256", "phash")

# IJG standard luminance quantisation table (quality 50); used to estimate the JPEG quality of the source files.
_IJG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.int64)


# --------------------------------------------------------------------------- text files
def class_of(image_id: str) -> str:
    return image_id.split("/", 1)[0]


def read_lines(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8-sig")
    return [line.strip() for line in text.splitlines() if line.strip()]


def write_lines(path: str | Path, lines: list[str]) -> None:
    """UTF-8 (no BOM), LF, trailing newline: byte-identical on every OS."""
    Path(path).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def load_classes(splits_dir: str | Path) -> list[str]:
    classes = read_lines(Path(splits_dir) / "classes.txt")
    if classes != sorted(set(classes)):
        raise ValueError("classes.txt must be sorted and unique")
    return classes


def read_split(splits_dir: str | Path, split: str) -> list[str]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = Path(splits_dir) / f"{split}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run scripts/prepare_splits.py first")
    return read_lines(path)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- per-image inspection
def estimate_jpeg_quality(pil_image) -> int | None:
    """IJG-equivalent quality of a JPEG, from the sum of its luma quantisation table.
    The sum does not depend on the table's storage order (natural vs zig-zag). Returns None for non-JPEGs."""
    tables = getattr(pil_image, "quantization", None)
    if not tables or 0 not in tables:
        return None
    observed = int(np.sum(tables[0]))
    best, best_err = None, None
    for q in range(1, 101):
        scale = 5000 // q if q < 50 else 200 - 2 * q
        table = np.clip((_IJG_LUMA * scale + 50) // 100, 1, 255)
        err = abs(int(table.sum()) - observed)
        if best_err is None or err < best_err:
            best, best_err = q, err
    return best


def inspect_image(path: str | Path) -> dict:
    """Everything the manifest and the audit need from one file. Never raises: errors go into `error`."""
    import imagehash
    from PIL import Image

    path = Path(path)
    out = {"sha256": "", "bytes": 0, "ok": False, "error": "", "format": "", "mode": "",
           "width": 0, "height": 0, "jpeg_quality": None, "phash": "",
           "mean_r": np.nan, "mean_g": np.nan, "mean_b": np.nan,
           "std_r": np.nan, "std_g": np.nan, "std_b": np.nan}
    try:
        data = path.read_bytes()
        out["sha256"], out["bytes"] = hashlib.sha256(data).hexdigest(), len(data)
        with Image.open(io.BytesIO(data)) as im:
            out.update(format=im.format or "", mode=im.mode, width=im.size[0], height=im.size[1],
                       jpeg_quality=estimate_jpeg_quality(im))
            im.load()                       # full decode: truncated/corrupt files raise here
            rgb = im.convert("RGB")
        x = np.asarray(rgb, dtype=np.float64) / 255.0
        mean, std = x.mean(axis=(0, 1)), x.std(axis=(0, 1))
        out.update(ok=True, phash=str(imagehash.phash(rgb)),
                   mean_r=mean[0], mean_g=mean[1], mean_b=mean[2], std_r=std[0], std_g=std[1], std_b=std[2])
    except Exception as e:  # noqa: BLE001 - the audit reports every failure instead of stopping
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def inspect_many(paths: list[Path], workers: int | None = None) -> list[dict]:
    """inspect_image over many files; workers=0 runs serially (debugging / tests)."""
    if workers == 0:
        return [inspect_image(p) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(inspect_image, paths, chunksize=64))


def build_manifest(root: str | Path, splits_dir: str | Path, workers: int | None = None):
    """Read the split files and inspect every image -> DataFrame sorted by image_id with the
    MANIFEST_COLUMNS first, then the inspection fields (ok, error, size, mode, colour stats, ...)."""
    import pandas as pd

    rows = [{"image_id": i, "class": class_of(i), "split": s} for s in SPLITS for i in read_split(splits_dir, s)]
    rows.sort(key=lambda r: r["image_id"])
    info = inspect_many([Path(root) / r["image_id"] for r in rows], workers)
    df = pd.DataFrame([{**r, **i} for r, i in zip(rows, info)])
    rest = [c for c in df.columns if c not in MANIFEST_COLUMNS]
    return df[list(MANIFEST_COLUMNS) + rest]


def write_manifest(df, path: str | Path) -> None:
    """Only MANIFEST_COLUMNS, sorted by image_id, LF line endings."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(MANIFEST_COLUMNS)
        for row in df.sort_values("image_id")[list(MANIFEST_COLUMNS)].itertuples(index=False):
            w.writerow(row)


def read_manifest(path: str | Path):
    import pandas as pd
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# --------------------------------------------------------------------------- duplicates
def _phash_to_uint64(hexes) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def find_near_duplicates(manifest, max_hamming: int = 4, cross_split_only: bool = True, block: int = 256):
    """Pairs of images whose pHash Hamming distance is <= max_hamming.

    cross_split_only=True (default) keeps only pairs in DIFFERENT splits (potential leakage).
    How to handle them goes into docs/protocol.md BEFORE any test result is seen.
    Returns a DataFrame: a, b, split_a, split_b, class_a, class_b, hamming (a < b).
    """
    import pandas as pd

    m = manifest[manifest["phash"].astype(str).str.len() > 0].sort_values("image_id").reset_index(drop=True)
    h = _phash_to_uint64(m["phash"])
    split = m["split"].to_numpy()
    out = []
    for start in range(0, len(h), block):
        a = np.arange(start, min(start + block, len(h)))
        d = np.bitwise_count(h[a, None] ^ h[None, :])           # (block, N) Hamming distances
        ia, ib = np.nonzero(d <= max_hamming)
        ia = a[ia]
        keep = ib > ia                                          # each unordered pair once, no self-pairs
        if cross_split_only:
            keep &= split[ia] != split[ib]
        for i, j in zip(ia[keep], ib[keep]):
            out.append((m.at[i, "image_id"], m.at[j, "image_id"], m.at[i, "split"], m.at[j, "split"],
                        m.at[i, "class"], m.at[j, "class"], int(d[i - start, j])))
    return pd.DataFrame(out, columns=["a", "b", "split_a", "split_b", "class_a", "class_b", "hamming"])


def find_exact_duplicates(manifest):
    """Pairs of files with identical bytes (same sha256). Same columns as find_near_duplicates (hamming=0)."""
    import pandas as pd

    out = []
    for _, g in manifest.sort_values("image_id").groupby("sha256"):
        if len(g) < 2:
            continue
        r = g.to_dict("records")
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                out.append((r[i]["image_id"], r[j]["image_id"], r[i]["split"], r[j]["split"],
                            r[i]["class"], r[j]["class"], 0))
    return pd.DataFrame(out, columns=["a", "b", "split_a", "split_b", "class_a", "class_b", "hamming"])


def pixel_mae(path_a: str | Path, path_b: str | Path, size: int = 64) -> float:
    """Mean absolute difference (0-255) of the two images as size x size greyscale.
    Separates real duplicates (MAE ~ 0-3) from pHash collisions between different-looking images."""
    from PIL import Image

    def load(p):
        with Image.open(p) as im:
            return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float32)
    return float(np.abs(load(path_a) - load(path_b)).mean())


# --------------------------------------------------------------------------- data-scarcity subsets
def stratified_fraction(image_ids: list[str], labels: list[int], fraction: float, seed: int) -> list[str]:
    """Keep `fraction` of each class (rounded half up, at least 1), seeded, in the original order.

    Nested: each class is permuted once by (seed, label) and the subset is a prefix of that
    permutation, so with the same seed the 25% subset lies inside the 50% one.
    Use a fixed subset seed (independent of the training seed) so all models see the same images.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if len(image_ids) != len(labels):
        raise ValueError("image_ids and labels differ in length")
    if fraction == 1.0:
        return list(image_ids)
    by_label: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        by_label[int(lab)].append(i)
    keep: list[int] = []
    for lab in sorted(by_label):
        idx = by_label[lab]
        order = np.random.default_rng([int(seed), lab]).permutation(len(idx))
        k = max(1, int(np.floor(fraction * len(idx) + 0.5)))
        keep.extend(idx[j] for j in order[:k])
    return [image_ids[i] for i in sorted(keep)]
