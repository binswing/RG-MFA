"""Dataset audit: counts, corrupt files, exact (sha256) and near (pHash) duplicates across splits.

Writes results/tables/dataset_audit.csv and a short report for docs/decisions.md.
Re-decodes and re-hashes every image, so it doubles as "is my local copy identical to the manifest?"

Outputs
    results/tables/dataset_audit.md           summary report (paste the key numbers into docs/decisions.md)
    results/tables/dataset_audit.csv          per-class counts per split + colour / JPEG statistics (EDA)
    results/tables/dataset_duplicates.csv     exact + near-duplicate pairs (pHash distance, pixel MAE, splits)
    results/figures/dataset_class_examples.png      one train image per class
    results/figures/dataset_near_duplicates.png     cross-split candidate pairs, for visual review

Owner: TV2.  Usage:
    python scripts/audit_dataset.py --max-hamming 4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rgmfa.data.splits import (SPLITS, build_manifest, find_exact_duplicates, find_near_duplicates, load_classes,
                               pixel_mae, read_manifest, read_split)
from rgmfa.data.transforms import IMAGENET_MEAN, IMAGENET_STD

LIKELY_DUP_MAE = 5.0        # pixel MAE (0-255, 64x64 grey) below which a pHash pair is called a likely duplicate
MAX_PIXEL_CHECKS = 20000    # pixel-check every candidate pair up to this many (cross-split pairs always)


def channel_stats(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Dataset mean/std per channel from per-image means/stds (all images have the same pixel count)."""
    m = df[["mean_r", "mean_g", "mean_b"]].to_numpy()
    s = df[["std_r", "std_g", "std_b"]].to_numpy()
    mean = m.mean(0)
    return mean, np.sqrt((s ** 2 + m ** 2).mean(0) - mean ** 2)


def class_examples_figure(root: Path, classes: list[str], train_ids: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    first = {}
    for i in train_ids:
        first.setdefault(i.split("/")[0], i)
    cols = 9
    rows = int(np.ceil(len(classes) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.85))
    for ax in axes.flat:
        ax.axis("off")
    for ax, c in zip(axes.flat, classes):
        with Image.open(root / first[c]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(c.replace("_", " "), fontsize=7)
    fig.suptitle("NWPU-RESISC45: first train image of each class (CC BY-NC 4.0, Cheng et al. 2017)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pairs_figure(root: Path, pairs: pd.DataFrame, path: Path, title: str, per_row: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = int(np.ceil(len(pairs) / per_row))
    fig, axes = plt.subplots(rows, 2 * per_row, figsize=(2 * per_row * 1.5, rows * 1.9), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, r in enumerate(pairs.itertuples(index=False)):
        for j, (iid, split) in enumerate(((r.a, r.split_a), (r.b, r.split_b))):
            ax = axes[k // per_row, 2 * (k % per_row) + j]
            with Image.open(root / iid) as im:
                ax.imshow(im.convert("RGB"))
            head = f"d={r.hamming}  MAE={r.pixel_mae:.1f}" if j == 0 else ""
            ax.set_title(f"{head}\n{split}: {iid.split('/')[1]}", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", default="data/splits/manifest.csv")
    p.add_argument("--max-hamming", type=int, default=4)
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--figures", default="results/figures")
    p.add_argument("--workers", type=int, default=None, help="processes for decoding (0 = serial)")
    p.add_argument("--show", type=int, default=24, help="max cross-split pairs in the review figure")
    a = p.parse_args()

    root, splits_dir = Path(a.root), Path(a.splits_dir)
    tables, figures = Path(a.tables), Path(a.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []

    # ---- 1. split files vs manifest
    classes = load_classes(splits_dir)
    split_ids = {s: read_split(splits_dir, s) for s in SPLITS}
    manifest = read_manifest(a.manifest)
    from_lists = {(i, s) for s in SPLITS for i in split_ids[s]}
    if set(zip(manifest["image_id"], manifest["split"])) != from_lists:
        problems.append("manifest.csv does not match the split lists")

    # ---- 2. re-inspect every image
    print(f"Decoding + hashing {len(manifest)} images ...")
    df = build_manifest(root, splits_dir, workers=a.workers)
    df = df.merge(manifest[["image_id", "sha256", "phash"]].rename(columns={"sha256": "sha256_manifest",
                                                                           "phash": "phash_manifest"}),
                  on="image_id", how="left")
    n_bad = int((~df["ok"]).sum())
    sha_mismatch = df[df["sha256"] != df["sha256_manifest"]]
    phash_mismatch = df[df["ok"] & (df["phash"] != df["phash_manifest"])]
    not_256 = df[df["ok"] & ((df["width"] != 256) | (df["height"] != 256))]
    not_rgb = df[df["ok"] & (df["mode"] != "RGB")]
    not_jpeg = df[df["ok"] & (df["format"] != "JPEG")]
    for name, sub in (("failed to decode", df[~df["ok"]]), ("sha256 differs from manifest", sha_mismatch),
                      ("size is not 256x256", not_256), ("mode is not RGB", not_rgb), ("not a JPEG", not_jpeg)):
        if len(sub):
            problems.append(f"{len(sub)} images {name}, e.g. {sub['image_id'].head(3).tolist()}")

    # ---- 3. duplicates
    good = df[df["ok"]]
    exact = find_exact_duplicates(good).assign(kind="exact")
    near = find_near_duplicates(good, a.max_hamming, cross_split_only=False).assign(kind="near")
    near = near[~near.set_index(["a", "b"]).index.isin(exact.set_index(["a", "b"]).index)]
    pairs = pd.concat([exact, near], ignore_index=True)
    pairs["cross_split"] = pairs["split_a"] != pairs["split_b"]
    pairs["same_class"] = pairs["class_a"] == pairs["class_b"]
    check = pairs["cross_split"] | (len(pairs) <= MAX_PIXEL_CHECKS)
    print(f"Pixel-checking {int(check.sum())} candidate pairs ...")
    pairs["pixel_mae"] = np.nan
    pairs.loc[check, "pixel_mae"] = [pixel_mae(root / x, root / y) for x, y in pairs.loc[check, ["a", "b"]].values]
    pairs["likely_duplicate"] = pairs["pixel_mae"] <= LIKELY_DUP_MAE
    pairs = pairs.sort_values(["cross_split", "hamming", "pixel_mae"], ascending=[False, True, True])
    pairs.to_csv(tables / "dataset_duplicates.csv", index=False, lineterminator="\n", float_format="%.3f")
    cross = pairs[pairs["cross_split"]]

    # ---- 4. EDA per class
    df["label"] = df["class"].map({c: i for i, c in enumerate(classes)})
    df["brightness"] = df[["mean_r", "mean_g", "mean_b"]].mean(axis=1)
    per_class = (df.groupby("class")
                 .agg(label=("label", "first"),
                      n_train=("split", lambda s: int((s == "train").sum())),
                      n_val=("split", lambda s: int((s == "val").sum())),
                      n_test=("split", lambda s: int((s == "test").sum())),
                      n_total=("split", "size"),
                      mean_r=("mean_r", "mean"), mean_g=("mean_g", "mean"), mean_b=("mean_b", "mean"),
                      std_r=("std_r", "mean"), std_g=("std_g", "mean"), std_b=("std_b", "mean"),
                      brightness=("brightness", "mean"),
                      jpeg_quality_median=("jpeg_quality", "median"),
                      kbytes_mean=("bytes", lambda b: b.mean() / 1024))
                 .reset_index().sort_values("label"))
    per_class.to_csv(tables / "dataset_audit.csv", index=False, lineterminator="\n", float_format="%.4f")

    # ---- 5. figures
    class_examples_figure(root, classes, sorted(split_ids["train"]), figures / "dataset_class_examples.png")
    if len(cross):
        shown = cross.head(a.show)
        pairs_figure(root, shown, figures / "dataset_near_duplicates.png",
                     f"Cross-split pHash candidates (d <= {a.max_hamming}), {len(shown)} of {len(cross)}, "
                     f"sorted by distance then pixel MAE")

    # ---- 6. report
    train = df[df["split"] == "train"]
    mean, std = channel_stats(train)
    q = df["jpeg_quality"].dropna()
    split_counts = per_class[["n_train", "n_val", "n_test"]]

    def pair_counts(sub: pd.DataFrame) -> str:
        return (f"{len(sub)} pairs ({int(sub['cross_split'].sum())} cross-split, "
                f"{int((sub['cross_split'] & sub['likely_duplicate']).sum())} cross-split with pixel MAE <= {LIKELY_DUP_MAE:g}, "
                f"{int((sub['cross_split'] & ~sub['same_class']).sum())} cross-split with different labels)")

    lines = [
        "# RESISC45 dataset audit",
        "",
        f"Generated by `scripts/audit_dataset.py --max-hamming {a.max_hamming}`; manifest `{a.manifest}`.",
        "",
        "## Integrity",
        f"- Images: {len(df)} in {df['class'].nunique()} classes; per class {sorted(set(per_class['n_total']))}.",
        f"- Splits: train {len(split_ids['train'])}, val {len(split_ids['val'])}, test {len(split_ids['test'])}; "
        f"disjoint and complete: {'yes' if not problems or 'manifest' not in problems[0] else 'NO'}.",
        f"- Decode failures: {n_bad}. SHA256 mismatches vs manifest: {len(sha_mismatch)}. "
        f"pHash mismatches vs manifest: {len(phash_mismatch)}.",
        f"- Size {sorted(set(zip(good['width'], good['height'])))}, mode {sorted(set(good['mode']))}, "
        f"format {sorted(set(good['format']))}.",
        "",
        "## Split balance (TorchGeo / Neumann et al. lists are NOT class-stratified)",
        f"- Per-class images, min/median/max: train {split_counts['n_train'].min()}/{int(split_counts['n_train'].median())}/"
        f"{split_counts['n_train'].max()}, val {split_counts['n_val'].min()}/{int(split_counts['n_val'].median())}/"
        f"{split_counts['n_val'].max()}, test {split_counts['n_test'].min()}/{int(split_counts['n_test'].median())}/"
        f"{split_counts['n_test'].max()} (a stratified 60/20/20 split would give 420/140/140).",
        "- Consequence: on val/test, overall accuracy and macro-F1 weight the classes differently; report both.",
        "",
        "## Duplicates",
        f"- Exact (identical bytes): {pair_counts(pairs[pairs['kind'] == 'exact'])}.",
        f"- Near (pHash Hamming <= {a.max_hamming}, not exact): {pair_counts(pairs[pairs['kind'] == 'near'])}.",
        f"- Cross-split pairs by split: {cross.groupby(['split_a', 'split_b']).size().to_dict() if len(cross) else {}}.",
        f"- Distinct val/test images in a cross-split pair with pixel MAE <= {LIKELY_DUP_MAE:g}: "
        f"{len(set(cross.loc[cross['likely_duplicate'] & (cross['split_a'] != 'train'), 'a']) | set(cross.loc[cross['likely_duplicate'] & (cross['split_b'] != 'train'), 'b']))}.",
        "- All pairs: `results/tables/dataset_duplicates.csv`. Visual check: `results/figures/dataset_near_duplicates.png`.",
        "- Handling is a protocol decision (docs/protocol.md section 1), to be fixed before any test result is seen.",
        "",
        "## EDA",
        f"- Source JPEG quality (IJG-equivalent estimate): min {int(q.min())}, median {int(q.median())}, max {int(q.max())}; "
        f"share >= 90: {(q >= 90).mean():.1%}. The eval suite's JPEG L1 is q=80.",
        f"- Mean file size {df['bytes'].mean() / 1024:.1f} KiB.",
        f"- Train RGB mean {np.round(mean, 3).tolist()} / std {np.round(std, 3).tolist()} "
        f"vs ImageNet {list(IMAGENET_MEAN)} / {list(IMAGENET_STD)} (informational only: normalisation stays ImageNet).",
        f"- Darkest / brightest classes (mean intensity): "
        f"{per_class.nsmallest(3, 'brightness')['class'].tolist()} / {per_class.nlargest(3, 'brightness')['class'].tolist()}.",
        "- Per-class table: `results/tables/dataset_audit.csv`. Class examples: `results/figures/dataset_class_examples.png`.",
        "",
        "## Problems",
        *(["- " + x for x in problems] or ["- none"]),
        "",
    ]
    (tables / "dataset_audit.md").write_bytes("\n".join(lines).encode("utf-8"))
    print("\n".join(lines))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
