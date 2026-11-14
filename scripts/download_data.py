"""Download the pinned RESISC45 files (TorchGeo mirror), verify SHA256, unzip into data/raw.

Every machine (laptops, Kaggle, Colab) must use THIS source so the images are byte-identical to
data/splits/manifest.csv. Files that are already present and verified are not downloaded again.
After it finishes, run scripts/verify_data.py.

Owner: TV2.  Usage:
    python scripts/download_data.py                      # -> data/raw/{NWPU-RESISC45.zip, resisc45-*.txt, NWPU-RESISC45/}
    python scripts/download_data.py --out /kaggle/working/raw
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

from rgmfa.data.splits import SOURCE_SHA256, SOURCE_URL, file_sha256

N_IMAGES = 31500


def download(name: str, out: Path) -> None:
    dest = out / name
    if dest.is_file() and file_sha256(dest) == SOURCE_SHA256[name]:
        print(f"  [ok]   {name} already present and verified")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"  [get]  {SOURCE_URL}{name}")
    with urllib.request.urlopen(SOURCE_URL + name, timeout=60) as r, open(part, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r         {done / 2**20:7.1f} / {total / 2**20:.1f} MiB", end="", flush=True)
    print()
    got = file_sha256(part)
    if got != SOURCE_SHA256[name]:
        part.unlink()
        sys.exit(f"ERROR: {name}: sha256 {got} != pinned {SOURCE_SHA256[name]}")
    part.replace(dest)
    print(f"  [ok]   {name} verified")


def extract(zip_path: Path, out: Path) -> None:
    folder = out / "NWPU-RESISC45"
    if folder.is_dir() and sum(1 for _ in folder.glob("*/*.jpg")) == N_IMAGES:
        print(f"  [ok]   {folder} already has {N_IMAGES} images")
        return
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():                          # refuse absolute paths / ".." (zip slip)
            if Path(m).is_absolute() or ".." in Path(m).parts:
                sys.exit(f"ERROR: unsafe path in zip: {m}")
        z.extractall(out)
    n = sum(1 for _ in folder.glob("*/*.jpg"))
    if n != N_IMAGES:
        sys.exit(f"ERROR: extracted {n} images into {folder}, expected {N_IMAGES}")
    print(f"  [ok]   extracted {n} images into {folder}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/raw")
    p.add_argument("--files", nargs="*", default=list(SOURCE_SHA256), choices=list(SOURCE_SHA256),
                   help="subset of the pinned files (default: all)")
    p.add_argument("--no-extract", action="store_true")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.files:
        download(name, out)
    if not a.no_extract and "NWPU-RESISC45.zip" in a.files:
        extract(out / "NWPU-RESISC45.zip", out)
    print("Next: python scripts/verify_data.py" + (f" --root {out / 'NWPU-RESISC45'}" if a.out != "data/raw" else ""))


if __name__ == "__main__":
    main()
