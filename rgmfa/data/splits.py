"""Split lists, manifest, exclusions, verification and audit helpers.  Owner: TV2.

Image ID = relative path "<class>/<class>_<nnn>.jpg" (forward slashes), unique over the dataset.
data/splits/ (committed; the single source of truth for every machine):
    classes.txt          45 class folder names, sorted; line index = label
    train/val/test.txt   IDs actually used, one per line, sorted (TorchGeo lists minus exclusions.csv)
    exclusions.csv       val/test images removed from evaluation (cross-split duplicates), with the evidence
    manifest.csv         all 31,500 images: image_id, class, split (train|val|test|excluded), sha256, phash
    SHA256SUMS           hashes of the files above. sha256(manifest.csv) identifies the data version in run logs.
Raw images are never modified or deleted: every machine holds the byte-identical pinned TorchGeo copy,
and decisions such as exclusions live only in these files. Every text file is UTF-8 with LF line endings,
so hashes are OS-independent (.gitattributes keeps it that way on checkout).
"""
from __future__ import annotations

import csv
import hashlib
import io
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
MANIFEST_COLUMNS = ("image_id", "class", "split", "sha256", "phash")
EXCLUSION_COLUMNS = ("image_id", "source_split", "duplicate_of", "duplicate_split", "kind", "hamming",
                     "transform", "pixel_mae")

# Pinned source: torchgeo/datasets/resisc45.py (HF mirror isaaccorley/resisc45 @ 883edc0).
SOURCE_URL = "https://hf.co/datasets/isaaccorley/resisc45/resolve/883edc0eee77b2c84225472f10f126e3ed83fa6e/"
SOURCE_SHA256 = {
    "NWPU-RESISC45.zip": "beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53",
    "resisc45-train.txt": "ecfa963be4d85eac83665f8be8634abcb4fe6f3546472cc0e87999e2cab4449b",
    "resisc45-val.txt": "08d81f642526bec240589000af7f49a47e8d071a6e7925b0f36246a78ab64342",
    "resisc45-test.txt": "e0927e80130b47317a2f18520d98382b6fc56f0d3edd3345140f7d02267c3805",
}

# The 8 symmetries of the square (flips + 90 degree rotations), as PIL transpose ops; index 0 = identity.
DIHEDRAL = ("identity", "rot90", "rot180", "rot270", "flip_lr", "flip_tb", "transpose", "transverse")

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


def text_sha256(path: str | Path) -> str:
    """sha256 of a text file with CRLF normalised to LF: the same value on every OS. Git checks text files out with
    CRLF on Windows (core.autocrlf) and LF elsewhere, so file_sha256 of e.g. eval_suite.yaml would differ between
    machines for the same commit. For an LF file this equals file_sha256 and git's own blob content hash input."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_sha256sums(splits_dir: str | Path, names: list[str]) -> list[str]:
    """SHA256SUMS in `sha256sum -c` format, sorted by name. Returns the lines."""
    d = Path(splits_dir)
    lines = [f"{file_sha256(d / n)}  {n}" for n in sorted(names)]
    write_lines(d / "SHA256SUMS", lines)
    return lines


def read_sha256sums(splits_dir: str | Path) -> dict[str, str]:
    path = Path(splits_dir) / "SHA256SUMS"
    if not path.is_file():
        return {}
    return {name: digest for digest, name in (line.split("  ", 1) for line in read_lines(path))}


def check_split_files(splits_dir: str | Path, names: list[str]) -> None:
    """Raise if any of `names` differs from SHA256SUMS (hand edits, CRLF conversion, stale regeneration).
    No-op when the directory has no SHA256SUMS (e.g. synthetic test fixtures)."""
    sums = read_sha256sums(splits_dir)
    for n in names:
        if n in sums and file_sha256(Path(splits_dir) / n) != sums[n]:
            raise ValueError(f"{Path(splits_dir) / n} does not match SHA256SUMS. Restore it from git "
                             f"(git checkout -- data/splits) instead of editing split files by hand.")


def read_exclusions(splits_dir: str | Path):
    """exclusions.csv as a DataFrame (empty with the right columns when the file does not exist)."""
    import pandas as pd
    path = Path(splits_dir) / "exclusions.csv"
    if not path.is_file():
        return pd.DataFrame(columns=EXCLUSION_COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_exclusions(df, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(EXCLUSION_COLUMNS)
        for row in df.sort_values("image_id")[list(EXCLUSION_COLUMNS)].itertuples(index=False):
            w.writerow(row)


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


def dihedral(pil_image, k: int):
    """k-th symmetry of the square (see DIHEDRAL) applied to a PIL image."""
    from PIL import Image
    T = Image.Transpose
    ops = (None, T.ROTATE_90, T.ROTATE_180, T.ROTATE_270, T.FLIP_LEFT_RIGHT, T.FLIP_TOP_BOTTOM,
           T.TRANSPOSE, T.TRANSVERSE)
    return pil_image if ops[k] is None else pil_image.transpose(ops[k])


def inspect_image(path: str | Path, dihedral_hashes: bool = False) -> dict:
    """Everything the manifest and the audit need from one file. Never raises: errors go into `error`.
    dihedral_hashes=True adds phash_d8: the pHash of all 8 flips/rotations, ';'-joined (index 0 = phash)."""
    import imagehash
    from PIL import Image

    path = Path(path)
    out = {"sha256": "", "bytes": 0, "ok": False, "error": "", "format": "", "mode": "",
           "width": 0, "height": 0, "jpeg_quality": None, "phash": "",
           "mean_r": np.nan, "mean_g": np.nan, "mean_b": np.nan,
           "std_r": np.nan, "std_g": np.nan, "std_b": np.nan}
    if dihedral_hashes:
        out["phash_d8"] = ""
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
        if dihedral_hashes:
            out["phash_d8"] = ";".join([out["phash"]] + [str(imagehash.phash(dihedral(rgb, k))) for k in range(1, 8)])
    except Exception as e:  # noqa: BLE001 - the audit reports every failure instead of stopping
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def inspect_many(paths: list[Path], workers: int | None = None, dihedral_hashes: bool = False) -> list[dict]:
    """inspect_image over many files; workers=0 runs serially (debugging / tests)."""
    fn = partial(inspect_image, dihedral_hashes=dihedral_hashes)
    if workers == 0:
        return [fn(p) for p in paths]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, paths, chunksize=64))


def build_manifest(root: str | Path, splits_dir: str | Path, workers: int | None = None,
                   dihedral_hashes: bool = False):
    """Split lists + exclusions.csv -> inspect every image -> DataFrame sorted by image_id, with the
    MANIFEST_COLUMNS first (excluded images get split="excluded"), then the inspection fields."""
    import pandas as pd

    rows = [{"image_id": i, "class": class_of(i), "split": s} for s in SPLITS for i in read_split(splits_dir, s)]
    listed = {r["image_id"] for r in rows}        # lists win while exclusions.csv is newer than the lists
    rows += [{"image_id": i, "class": class_of(i), "split": "excluded"}
             for i in read_exclusions(splits_dir)["image_id"] if i not in listed]
    rows.sort(key=lambda r: r["image_id"])
    info = inspect_many([Path(root) / r["image_id"] for r in rows], workers, dihedral_hashes)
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


# --------------------------------------------------------------------------- verification (any machine)
def verify_data(root: str | Path, splits_dir: str | Path, sample: int | None = None,
                workers: int = 8) -> list[str]:
    """Is this machine's copy identical to the team's? Returns a list of problems (empty = OK).
    1. every file listed in SHA256SUMS matches;  2. every manifest image exists and its sha256 matches
    (all 31,500, or `sample` evenly spaced ones for a quick start-of-run check);  3. no extra/missing JPEGs."""
    root, splits_dir = Path(root), Path(splits_dir)
    problems = []
    sums = read_sha256sums(splits_dir)
    if not sums:
        return [f"{splits_dir / 'SHA256SUMS'} missing"]
    for name, digest in sums.items():
        p = splits_dir / name
        if not p.is_file() or file_sha256(p) != digest:
            problems.append(f"{p} missing or differs from SHA256SUMS")
    manifest = read_manifest(splits_dir / "manifest.csv")
    rows = list(zip(manifest["image_id"], manifest["sha256"]))
    if sample:
        rows = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, min(sample, len(rows)))]

    def check(item):
        image_id, digest = item
        p = root / image_id
        if not p.is_file():
            return f"missing image {image_id}"
        return None if file_sha256(p) == digest else f"sha256 mismatch {image_id}"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        bad = [r for r in ex.map(check, rows) if r]
    problems += bad[:20] + ([f"... and {len(bad) - 20} more image problems"] if len(bad) > 20 else [])
    if not sample and root.is_dir():
        on_disk = {f"{p.parent.name}/{p.name}" for p in root.glob("*/*.jpg")}
        extra = sorted(on_disk - set(manifest["image_id"]))
        if extra:
            problems.append(f"{len(extra)} JPEGs on disk are not in the manifest, e.g. {extra[:3]}")
    return problems


# --------------------------------------------------------------------------- duplicates
def _phash_to_uint64(hexes) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def find_near_duplicates(manifest, max_hamming: int = 4, cross_split_only: bool = True, block: int = 256,
                         split_col: str = "split", dihedral_hashes: bool = False):
    """Pairs of images whose pHash Hamming distance is <= max_hamming.

    cross_split_only=True (default) keeps only pairs in DIFFERENT splits (potential leakage).
    dihedral_hashes=True uses the manifest's phash_d8 column and takes the minimum distance over all
    8 flips/rotations of either image, so rotated or mirrored copies are found too (training uses
    flips + rot90, so such a copy across splits leaks exactly like an identical one).
    How to handle the pairs goes into docs/protocol.md BEFORE any test result is seen.
    Returns a DataFrame: a, b, split_a, split_b, class_a, class_b, hamming (a < b).
    """
    import pandas as pd

    m = manifest[manifest["phash"].astype(str).str.len() > 0].sort_values("image_id").reset_index(drop=True)
    if dihedral_hashes:
        h = np.stack([_phash_to_uint64(s.split(";")) for s in m["phash_d8"]])          # (N, 8)
    else:
        h = _phash_to_uint64(m["phash"])[:, None]                                    # (N, 1)
    split = m[split_col].to_numpy()
    out = []
    for start in range(0, len(h), block):
        a = np.arange(start, min(start + block, len(h)))
        d = np.full((len(a), len(h)), 64, dtype=np.uint8)
        for t in range(h.shape[1]):                                  # transform b, then transform a
            d = np.minimum(d, np.bitwise_count(h[a, 0, None] ^ h[None, :, t]))
            d = np.minimum(d, np.bitwise_count(h[a, t, None] ^ h[None, :, 0]))
        ia, ib = np.nonzero(d <= max_hamming)
        ia = a[ia]
        keep = ib > ia                                               # each unordered pair once, no self-pairs
        if cross_split_only:
            keep &= split[ia] != split[ib]
        for i, j in zip(ia[keep], ib[keep]):
            out.append((m.at[i, "image_id"], m.at[j, "image_id"], split[i], split[j],
                        m.at[i, "class"], m.at[j, "class"], int(d[i - start, j])))
    return pd.DataFrame(out, columns=["a", "b", "split_a", "split_b", "class_a", "class_b", "hamming"])


def find_exact_duplicates(manifest, split_col: str = "split"):
    """Pairs of files with identical bytes (same sha256). Same columns as find_near_duplicates (hamming=0)."""
    import pandas as pd

    out = []
    for _, g in manifest.sort_values("image_id").groupby("sha256"):
        if len(g) < 2:
            continue
        r = g.to_dict("records")
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                out.append((r[i]["image_id"], r[j]["image_id"], r[i][split_col], r[j][split_col],
                            r[i]["class"], r[j]["class"], 0))
    return pd.DataFrame(out, columns=["a", "b", "split_a", "split_b", "class_a", "class_b", "hamming"])


def pixel_mae(path_a: str | Path, path_b: str | Path, size: int = 64) -> tuple[float, str]:
    """Smallest mean absolute difference (0-255) between image a and any flip/rotation of image b,
    both as size x size greyscale, plus the name of that transform. Separates real duplicates
    (MAE ~ 0-3) from pHash collisions between different-looking images."""
    from PIL import Image

    def load(p):
        with Image.open(p) as im:
            return im.convert("L").resize((size, size), Image.BILINEAR)
    a = np.asarray(load(path_a), dtype=np.float32)
    b = load(path_b)
    maes = [float(np.abs(a - np.asarray(dihedral(b, k), dtype=np.float32)).mean()) for k in range(8)]
    k = int(np.argmin(maes))
    return maes[k], DIHEDRAL[k]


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
