"""Dataset audit: counts, corrupt files, exact (sha256) and near (pHash) duplicates across splits.

Writes results/tables/dataset_audit.csv and a short report for docs/decisions.md.
Re-decodes and re-hashes every image, so it doubles as "is my local copy identical to the manifest?"
Near duplicates are searched over all 8 flips/rotations (training uses flips + rot90, so a rotated copy
across splits leaks like an identical one); --no-dihedral restricts it to the plain pHash.

Exclusion rule (docs/protocol.md section 1): for every likely duplicate pair across splits (exact sha256, or
pHash distance <= --max-hamming and pixel MAE <= 10 after the best flip/rotation), the member in the LATER
split (order train < val < test) is excluded from evaluation; train is never changed. Rotated copies are often
resampled with a 1 px offset (MAE ~7), while pHash collisions between different scenes score ~50.
--write-exclusions writes that proposal to data/splits/exclusions.csv. Always confirm it visually.
Review results/figures/dataset_near_duplicates.png, then run prepare_splits.py and commit data/splits/.
The audit exits with an error while a cross-split duplicate is not excluded.

Outputs
    results/tables/dataset_audit.md           summary report (paste the key numbers into docs/decisions.md)
    results/tables/dataset_audit.csv          per-class counts per split + colour / JPEG statistics (EDA)
    results/tables/dataset_duplicates.csv     exact + near-duplicate pairs (pHash distance, pixel MAE, splits)
    results/figures/dataset_class_examples.png      one train image per class
    results/figures/dataset_near_duplicates.png     cross-split candidate pairs, for visual review

Owner: TV2.  Usage:
    python scripts/audit_dataset.py --max-hamming 4
    python scripts/audit_dataset.py --write-exclusions     # then: prepare_splits.py, re-run the audit
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rgmfa.data.splits import (EXCLUSION_COLUMNS, SPLITS, build_manifest, find_exact_duplicates,
                               find_near_duplicates, load_classes, pixel_mae, read_exclusions, read_manifest,
                               read_split, write_exclusions)
from rgmfa.data.corruptions import EvalSuite
from rgmfa.data.transforms import IMAGENET_MEAN, IMAGENET_STD

LIKELY_DUP_MAE = 10.0       # pixel MAE (0-255, 64x64 grey, best flip/rotation) below which a pair is a likely duplicate
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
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
            head = f"d={r.hamming}  MAE={r.pixel_mae:.1f}  {r.transform}" if j == 0 else ""
            ax.set_title(f"{head}\n{split}: {iid.split('/')[1]}", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def propose_exclusions(cross: pd.DataFrame) -> pd.DataFrame:
    """The rule: in every likely-duplicate pair across splits, exclude the member in the later split
    (train < val < test). A val-test pair loses only its test member; train never changes."""
    rows = []
    for r in cross[cross["likely_duplicate"]].sort_values(["hamming", "pixel_mae"]).itertuples(index=False):
        me, my_split, other, other_split = ((r.a, r.split_a, r.b, r.split_b)
                                            if SPLIT_ORDER[r.split_a] > SPLIT_ORDER[r.split_b]
                                            else (r.b, r.split_b, r.a, r.split_a))
        rows.append({"image_id": me, "source_split": my_split, "duplicate_of": other,
                     "duplicate_split": other_split, "kind": r.kind, "hamming": r.hamming,
                     "transform": r.transform, "pixel_mae": f"{r.pixel_mae:.3f}"})
    df = pd.DataFrame(rows, columns=EXCLUSION_COLUMNS)
    return df.drop_duplicates("image_id", keep="first")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--manifest", default="data/splits/manifest.csv")
    p.add_argument("--max-hamming", type=int, default=4)
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml", help="for the JPEG-level note in the EDA")
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--figures", default="results/figures")
    p.add_argument("--workers", type=int, default=None, help="processes for decoding (0 = serial)")
    p.add_argument("--show", type=int, default=24, help="max cross-split pairs in the review figure")
    p.add_argument("--no-dihedral", action="store_true", help="plain pHash only (no flips/rotations)")
    p.add_argument("--write-exclusions", action="store_true",
                   help="write the rule's proposal to <splits-dir>/exclusions.csv (then run prepare_splits.py)")
    a = p.parse_args()

    root, splits_dir = Path(a.root), Path(a.splits_dir)
    tables, figures = Path(a.tables), Path(a.figures)
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    dihedral = not a.no_dihedral
    problems: list[str] = []

    # ---- 1. split files + exclusions vs manifest
    classes = load_classes(splits_dir)
    split_ids = {s: read_split(splits_dir, s) for s in SPLITS}
    excl = read_exclusions(splits_dir)
    manifest = read_manifest(a.manifest)
    from_lists = {(i, s) for s in SPLITS for i in split_ids[s]} | {(i, "excluded") for i in excl["image_id"]}
    if set(zip(manifest["image_id"], manifest["split"])) != from_lists:
        problems.append("manifest.csv does not match the split lists + exclusions.csv: re-run prepare_splits.py")

    # ---- 2. re-inspect every image
    print(f"Decoding + hashing {len(manifest)} images{' (8 flips/rotations each)' if dihedral else ''} ...")
    df = build_manifest(root, splits_dir, workers=a.workers, dihedral_hashes=dihedral)
    df = df.merge(manifest[["image_id", "sha256", "phash"]].rename(columns={"sha256": "sha256_manifest",
                                                                           "phash": "phash_manifest"}),
                  on="image_id", how="left")
    source = dict(zip(excl["image_id"], excl["source_split"]))
    df["source_split"] = [source.get(i, s) for i, s in zip(df["image_id"], df["split"])]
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

    # ---- 3. duplicates (on the SOURCE split, so excluded images still show up with their twin)
    good = df[df["ok"]]
    exact = find_exact_duplicates(good, split_col="source_split").assign(kind="exact")
    near = find_near_duplicates(good, a.max_hamming, cross_split_only=False, split_col="source_split",
                                dihedral_hashes=dihedral).assign(kind="near")
    near = near[~near.set_index(["a", "b"]).index.isin(exact.set_index(["a", "b"]).index)]
    pairs = pd.concat([exact, near], ignore_index=True)
    pairs["cross_split"] = pairs["split_a"] != pairs["split_b"]
    pairs["same_class"] = pairs["class_a"] == pairs["class_b"]
    check = pairs["cross_split"] | (len(pairs) <= MAX_PIXEL_CHECKS)
    print(f"Pixel-checking {int(check.sum())} candidate pairs ...")
    pairs["pixel_mae"], pairs["transform"] = np.nan, ""
    checked = [pixel_mae(root / x, root / y) for x, y in pairs.loc[check, ["a", "b"]].values]
    pairs.loc[check, "pixel_mae"] = [m for m, _ in checked]
    pairs.loc[check, "transform"] = [t for _, t in checked]
    pairs["likely_duplicate"] = pairs["pixel_mae"] <= LIKELY_DUP_MAE
    excluded = set(excl["image_id"])
    pairs["excluded_a"], pairs["excluded_b"] = pairs["a"].isin(excluded), pairs["b"].isin(excluded)
    pairs = pairs.sort_values(["cross_split", "hamming", "pixel_mae"], ascending=[False, True, True])
    pairs.to_csv(tables / "dataset_duplicates.csv", index=False, lineterminator="\n", float_format="%.3f")
    cross = pairs[pairs["cross_split"]]

    # ---- 4. exclusions: proposal under the rule vs the committed list
    proposal = propose_exclusions(cross)
    unresolved = sorted(set(proposal["image_id"]) - excluded)
    stale = sorted(excluded - set(proposal["image_id"]))
    if a.write_exclusions:
        write_exclusions(proposal, splits_dir / "exclusions.csv")
        print(f"Wrote {splits_dir / 'exclusions.csv'} ({len(proposal)} images). Review the figure, then run "
              f"prepare_splits.py and re-run this audit.")
    else:
        if unresolved:
            problems.append(f"{len(unresolved)} val/test images have a cross-split duplicate but are not excluded: "
                            f"{unresolved[:5]} (run with --write-exclusions, review, then prepare_splits.py)")
        if stale:
            problems.append(f"exclusions.csv lists images the rule no longer selects: {stale[:5]}")

    # ---- 5. EDA per class
    df["label"] = df["class"].map({c: i for i, c in enumerate(classes)})
    df["brightness"] = df[["mean_r", "mean_g", "mean_b"]].mean(axis=1)
    per_class = (df.groupby("class")
                 .agg(label=("label", "first"),
                      n_train=("split", lambda s: int((s == "train").sum())),
                      n_val=("split", lambda s: int((s == "val").sum())),
                      n_test=("split", lambda s: int((s == "test").sum())),
                      n_excluded=("split", lambda s: int((s == "excluded").sum())),
                      n_total=("split", "size"),
                      mean_r=("mean_r", "mean"), mean_g=("mean_g", "mean"), mean_b=("mean_b", "mean"),
                      std_r=("std_r", "mean"), std_g=("std_g", "mean"), std_b=("std_b", "mean"),
                      brightness=("brightness", "mean"),
                      jpeg_quality_median=("jpeg_quality", "median"),
                      kbytes_mean=("bytes", lambda b: b.mean() / 1024))
                 .reset_index().sort_values("label"))
    per_class.to_csv(tables / "dataset_audit.csv", index=False, lineterminator="\n", float_format="%.4f")

    # ---- 6. figures
    class_examples_figure(root, classes, sorted(split_ids["train"]), figures / "dataset_class_examples.png")
    if len(cross):
        shown = cross.head(a.show)
        pairs_figure(root, shown, figures / "dataset_near_duplicates.png",
                     f"Cross-split duplicate candidates (pHash d <= {a.max_hamming}"
                     f"{' over flips/rotations' if dihedral else ''}), {len(shown)} of {len(cross)}")

    # ---- 7. report
    train = df[df["split"] == "train"]
    mean, std = channel_stats(train)
    q = df["jpeg_quality"].dropna()
    suite = EvalSuite(a.suite)
    jpeg_levels = suite.families["jpeg"]["levels"]
    by_src =df.groupby(["class", "source_split"]).size().unstack(fill_value=0)

    def mmm(col: pd.Series) -> str:
        return f"{col.min()}/{int(col.median())}/{col.max()}"

    def pair_counts(sub: pd.DataFrame) -> str:
        return (f"{len(sub)} pairs ({int(sub['cross_split'].sum())} cross-split, "
                f"{int((sub['cross_split'] & sub['likely_duplicate']).sum())} cross-split with pixel MAE <= {LIKELY_DUP_MAE:g}, "
                f"{int((sub['cross_split'] & ~sub['same_class']).sum())} cross-split with different labels)")

    transformed = cross[cross["likely_duplicate"] & (cross["transform"] != "identity")]
    lines = [
        "# RESISC45 dataset audit",
        "",
        f"Generated by `scripts/audit_dataset.py --max-hamming {a.max_hamming}`"
        f"{'' if dihedral else ' --no-dihedral'}; manifest `{a.manifest}`.",
        "",
        "## Integrity",
        f"- Images: {len(df)} in {df['class'].nunique()} classes; per class {sorted(set(per_class['n_total']))}.",
        f"- Splits used: train {len(split_ids['train'])}, val {len(split_ids['val'])}, test {len(split_ids['test'])}, "
        f"excluded {len(excl)} (TorchGeo source lists: "
        f"{', '.join(f'{s} {int((df['source_split'] == s).sum())}' for s in SPLITS)}).",
        f"- Decode failures: {n_bad}. SHA256 mismatches vs manifest: {len(sha_mismatch)}. "
        f"pHash mismatches vs manifest: {len(phash_mismatch)}.",
        f"- Size {sorted(set(zip(good['width'], good['height'])))}, mode {sorted(set(good['mode']))}, "
        f"format {sorted(set(good['format']))}.",
        "",
        "## Split balance (TorchGeo / Neumann et al. lists are NOT class-stratified)",
        f"- Per-class images in the source lists, min/median/max: "
        f"{', '.join(f'{s} {mmm(by_src[s])}' for s in SPLITS)} (a stratified 60/20/20 split would give 420/140/140).",
        "- Consequence: on val/test, overall accuracy and macro-F1 weight the classes differently; report both.",
        "",
        "## Duplicates",
        f"- Search: exact sha256, and pHash Hamming <= {a.max_hamming}"
        f"{' minimised over the 8 flips/rotations of either image' if dihedral else ''}; "
        f"pixel MAE (64x64 grey, best flip/rotation) <= {LIKELY_DUP_MAE:g} = likely duplicate.",
        f"- Exact (identical bytes): {pair_counts(pairs[pairs['kind'] == 'exact'])}.",
        f"- Near (not exact): {pair_counts(pairs[pairs['kind'] == 'near'])}.",
        f"- Likely cross-split duplicates that are flipped/rotated copies: {len(transformed)}"
        f"{' ' + str(transformed[['a', 'b', 'transform']].values.tolist()) if len(transformed) else ''}.",
        f"- Cross-split pairs by source split: "
        f"{cross.groupby(['split_a', 'split_b']).size().to_dict() if len(cross) else {}}.",
        f"- Exclusion rule selects {len(proposal)} val/test images "
        f"({', '.join(f'{s} {int((proposal['source_split'] == s).sum())}' for s in ('val', 'test'))}); "
        f"exclusions.csv lists {len(excl)}; unresolved {len(unresolved)}.",
        "- All pairs: `results/tables/dataset_duplicates.csv`. Visual check: `results/figures/dataset_near_duplicates.png`.",
        "",
        "## EDA",
        f"- Source JPEG quality (IJG-equivalent estimate): min {int(q.min())}, median {int(q.median())}, max {int(q.max())}; "
        f"share >= 90: {(q >= 90).mean():.1%}. The eval suite's JPEG levels (v{suite.version}) are "
        f"q={'/'.join(str(lv) for lv in jpeg_levels)}"
        f"{', all below the source quality' if max(jpeg_levels) < q.min() else ' (a level at or above the source quality barely changes the image)'}.",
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
