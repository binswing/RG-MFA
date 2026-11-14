"""Build data/splits/{train,val,test}.txt + classes.txt + manifest.csv + SHA256SUMS.

Uses the TorchGeo RESISC45 split lists (Neumann et al., 60/20/20 = 18,900 / 6,300 / 6,300).
Fails loudly unless there are exactly 31,500 images, 45 classes and 700 images per class.

Owner: TV2.  Usage:
    python scripts/prepare_splits.py --root data/raw/NWPU-RESISC45
    python scripts/prepare_splits.py --root data/raw/NWPU-RESISC45 --check   # verify, write nothing
"""
import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

from rgmfa.data.splits import (SPLITS, build_manifest, class_of, file_sha256, read_lines, write_lines,
                               write_manifest)

# SHA256 published in torchgeo/datasets/resisc45.py (HF mirror isaaccorley/resisc45 @ 883edc0).
TORCHGEO_SHA256 = {
    "NWPU-RESISC45.zip": "beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53",
    "resisc45-train.txt": "ecfa963be4d85eac83665f8be8634abcb4fe6f3546472cc0e87999e2cab4449b",
    "resisc45-val.txt": "08d81f642526bec240589000af7f49a47e8d071a6e7925b0f36246a78ab64342",
    "resisc45-test.txt": "e0927e80130b47317a2f18520d98382b6fc56f0d3edd3345140f7d02267c3805",
}
EXPECTED = {"classes": 45, "per_class": 700, "total": 31500, "train": 18900, "val": 6300, "test": 6300}
OUTPUTS = ("classes.txt", "manifest.csv", "test.txt", "train.txt", "val.txt")


def fail(msg: str) -> None:
    sys.exit(f"ERROR: {msg}")


def check_source_checksums(lists_dir: Path) -> None:
    for name, expected in TORCHGEO_SHA256.items():
        p = lists_dir / name
        if not p.is_file():
            print(f"  [skip] {name}: not present")
            continue
        got = file_sha256(p)
        if got != expected:
            fail(f"{name}: sha256 {got} != TorchGeo {expected}. Different source? Record it in docs/decisions.md")
        print(f"  [ok]   {name}: sha256 matches TorchGeo")


def scan_images(root: Path) -> dict[str, list[str]]:
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if len(classes) != EXPECTED["classes"]:
        fail(f"{len(classes)} class folders in {root}, expected {EXPECTED['classes']}")
    files = {}
    for c in classes:
        names = sorted(p.name for p in (root / c).iterdir() if p.is_file())
        bad = [n for n in names if not (n.lower().endswith(".jpg") and n.rsplit("_", 1)[0] == c)]
        if bad:
            fail(f"{c}: unexpected files {bad[:5]}")
        if len(names) != EXPECTED["per_class"]:
            fail(f"{c}: {len(names)} images, expected {EXPECTED['per_class']}")
        files[c] = [f"{c}/{n}" for n in names]
    total = sum(len(v) for v in files.values())
    if total != EXPECTED["total"]:
        fail(f"{total} images, expected {EXPECTED['total']}")
    return files


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="data/splits")
    p.add_argument("--lists", default=None, help="folder with resisc45-{train,val,test}.txt (default: parent of --root)")
    p.add_argument("--workers", type=int, default=None, help="processes for hashing (0 = serial)")
    p.add_argument("--check", action="store_true", help="rebuild in a temp dir and compare with --out; write nothing")
    a = p.parse_args()

    root = Path(a.root)
    lists_dir = Path(a.lists) if a.lists else root.parent
    print(f"Source checksums ({lists_dir}):")
    check_source_checksums(lists_dir)

    files = scan_images(root)
    classes = sorted(files)
    all_ids = {i for v in files.values() for i in v}
    print(f"Images: {len(all_ids)} in {len(classes)} classes, {EXPECTED['per_class']} each")

    splits = {}
    for s in SPLITS:
        names = read_lines(lists_dir / f"resisc45-{s}.txt")
        ids = [f"{n.rsplit('_', 1)[0]}/{n}" for n in names]
        missing = [i for i in ids if i not in all_ids]
        if missing:
            fail(f"{s}: {len(missing)} listed images not found, e.g. {missing[:3]}")
        if len(set(ids)) != len(ids):
            fail(f"{s}: duplicate entries in the split list")
        if len(ids) != EXPECTED[s]:
            fail(f"{s}: {len(ids)} images, expected {EXPECTED[s]}")
        splits[s] = sorted(ids)
    union = set().union(*map(set, splits.values()))
    if sum(len(v) for v in splits.values()) != len(union):
        fail("splits overlap")
    if union != all_ids:
        fail(f"{len(all_ids - union)} images are in no split")

    per_class = {s: Counter(class_of(i) for i in splits[s]) for s in SPLITS}
    for s in SPLITS:
        counts = sorted(set(per_class[s].values()))
        print(f"  {s:5s}: {len(splits[s]):6d} images, per class min/max {counts[0]}/{counts[-1]}")

    out = Path(a.out)
    target = Path(tempfile.mkdtemp(prefix="splits_check_")) if a.check else out
    target.mkdir(parents=True, exist_ok=True)
    write_lines(target / "classes.txt", classes)
    for s in SPLITS:
        write_lines(target / f"{s}.txt", splits[s])

    print("Hashing + decoding every image for the manifest ...")
    df = build_manifest(root, target, workers=a.workers)
    bad = df[~df["ok"]]
    if len(bad):
        fail(f"{len(bad)} images failed to decode, e.g. {bad[['image_id', 'error']].head(3).values.tolist()}")
    write_manifest(df, target / "manifest.csv")
    sums = [f"{file_sha256(target / n)}  {n}" for n in OUTPUTS]
    write_lines(target / "SHA256SUMS", sums)

    if a.check:
        diff = [n for n in (*OUTPUTS, "SHA256SUMS")
                if not (out / n).is_file() or (out / n).read_bytes() != (target / n).read_bytes()]
        print("CHECK:", "identical to " + str(out) if not diff else f"DIFFERENT files: {diff} (rebuilt in {target})")
        sys.exit(1 if diff else 0)

    print(f"Wrote {out}/: {', '.join((*OUTPUTS, 'SHA256SUMS'))}")
    print("\n".join("  " + s for s in sums))
    print(f"manifest.csv sha256 (-> docs/protocol.md section 1): {file_sha256(out / 'manifest.csv')}")


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
