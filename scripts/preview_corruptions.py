"""Grid of every family x level on a few VAL images + PSNR/SSIM table + suite fingerprint.

Use it for the model-free half of the severity calibration (docs/protocol.md section 2: levels of
different families should hurt comparably; for unseen families PSNR/SSIM + this grid are the only
evidence before the freeze) and to write the fingerprint into configs/corruptions/eval_suite.yaml at the freeze.
PSNR/SSIM only describe the corruption itself (no model is involved), so previewing the unseen
families here does not break the "no unseen evaluation before the freeze" rule.

Outputs
    results/figures/corruption_preview.png      n val images x (clean + every condition)
    results/tables/corruption_calibration.csv   PSNR / SSIM / MAE per condition over --n-stats val images
    stdout                                      determinism checks + suite fingerprint

Owner: TV2.  Usage:
    python scripts/preview_corruptions.py --n 8 --write-fingerprint
    python scripts/preview_corruptions.py --paper paper/corruption_examples.pdf
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rgmfa.data.corruptions import FINGERPRINT_PROBE_SIZE, EvalSuite, FingerprintMismatch, apply
from rgmfa.data.dataset import fingerprint_probe
from rgmfa.data.splits import read_split
from rgmfa.data.transforms import build_eval_transform
from rgmfa.engine.reports import family_name


def load224(root: Path, image_id: str, t) -> np.ndarray:
    from PIL import Image
    with Image.open(root / image_id) as im:
        return t.geometric(im.convert("RGB"))


def evenly_spaced(ids: list[str], k: int) -> list[str]:
    ids = sorted(ids)
    return [ids[int(i)] for i in np.linspace(0, len(ids) - 1, min(k, len(ids)))]


def grid_figure(rows: list[tuple[str, np.ndarray]], suite: EvalSuite, conds, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 1 + len(conds)
    fig, axes = plt.subplots(len(rows), cols, figsize=(cols * 1.05, len(rows) * 1.12), squeeze=False)
    for r, (image_id, img) in enumerate(rows):
        panels = [("clean", img)] + [(f"{c.family.replace('_', ' ')}\nL{c.level_idx + 1} ({c.level})",
                                      suite.corruption(c)(img, image_id)) for c in conds]
        for col, (title, x) in enumerate(panels):
            ax = axes[r, col]
            ax.imshow(x)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(title, fontsize=6)
            if col == 0:
                ax.set_ylabel(image_id.split("/")[0].replace("_", " "), fontsize=6)
    fig.suptitle(f"Eval suite v{suite.version} (seed {suite.seed}) on val images; unseen = motion blur, haze",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97), pad=0.3, w_pad=0.1, h_pad=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def paper_figure(root: Path, suite: EvalSuite, val: list[str], t, path: Path, classes=("dense_residential", "forest")) -> None:
    """The paper's example figure: the first val image of each class, clean and under every family at its strongest level."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [c for c in suite.conditions(("seen", "unseen")) if c.level_idx == 2]
    ids = [next(i for i in sorted(val) if i.startswith(f"{name}/")) for name in classes]
    fig, axes = plt.subplots(len(ids), 1 + len(conds), figsize=(4.8, 1.75), squeeze=False)
    for r, (row, image_id) in enumerate(zip(axes, ids)):
        img = load224(root, image_id, t)
        panels = [("clean", img)] + [(family_name(c.family), suite.corruption(c)(img, image_id)) for c in conds]
        for ax, (title, x) in zip(row, panels):
            ax.imshow(x)
            ax.set(xticks=[], yticks=[])
            if r == 0:
                ax.set_title(title, fontsize=7, pad=2)
        row[0].set_ylabel(image_id.split("/")[0].replace("_", " "), fontsize=7)
    fig.subplots_adjust(left=.035, right=.998, bottom=.005, top=.93, wspace=.04, hspace=.04)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--write-fingerprint", action="store_true")
    p.add_argument("--n-stats", type=int, default=450, help="val images for PSNR/SSIM (evenly spaced)")
    p.add_argument("--n-probe", type=int, default=FINGERPRINT_PROBE_SIZE,
                   help="val images in the fingerprint probe set (only the default can be written to the yaml)")
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--figures", default="results/figures")
    p.add_argument("--paper", type=Path, help="only draw the paper's example figure into this file")
    a = p.parse_args()
    if a.write_fingerprint and a.n_probe != FINGERPRINT_PROBE_SIZE:
        p.error(f"--write-fingerprint needs the default --n-probe {FINGERPRINT_PROBE_SIZE}: "
                "every machine checks the yaml fingerprint on that probe set")

    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    root = Path(a.root)
    suite = EvalSuite(a.suite)
    conds = suite.conditions(("seen", "unseen"))
    t = build_eval_transform({})
    val = read_split(a.splits_dir, "val")
    if a.paper:
        paper_figure(root, suite, val, t, a.paper)
        print(a.paper)
        return
    Path(a.tables).mkdir(parents=True, exist_ok=True)
    Path(a.figures).mkdir(parents=True, exist_ok=True)

    # ---- determinism: same key -> same bytes; different seed / image -> different noise
    x0 = load224(root, val[0], t)
    ok = all(np.array_equal(apply(x0, c.family, c.level, val[0], suite.seed),
                            apply(x0, c.family, c.level, val[0], suite.seed)) for c in conds)
    noise = [c for c in conds if c.family == "gaussian_noise"][0]
    differs = not np.array_equal(apply(x0, "gaussian_noise", noise.level, val[0], suite.seed),
                                 apply(x0, "gaussian_noise", noise.level, val[0], suite.seed + 1))
    print(f"Determinism: same key -> identical output for all {len(conds)} conditions: {ok}; "
          f"other seed -> different noise: {differs}")

    # ---- calibration table
    ids = evenly_spaced(val, a.n_stats)
    print(f"PSNR/SSIM over {len(ids)} val images x {len(conds)} conditions ...")
    rows = []
    for image_id in ids:
        x = load224(root, image_id, t)
        for c in conds:
            y = suite.corruption(c)(x, image_id)
            mse = np.mean((x.astype(np.float64) - y) ** 2)
            rows.append({"family": c.family, "group": c.group, "level_idx": c.level_idx, "level": c.level,
                         "psnr": peak_signal_noise_ratio(x, y, data_range=255) if mse > 0 else np.inf,
                         "ssim": structural_similarity(x, y, channel_axis=-1, data_range=255),
                         "mae": np.abs(x.astype(np.float64) - y).mean()})
    df = pd.DataFrame(rows)
    order = {c.key: i for i, c in enumerate(conds)}
    table = (df.replace(np.inf, np.nan)
             .groupby(["family", "group", "level_idx", "level"], sort=False)
             .agg(psnr_mean=("psnr", "mean"), psnr_sd=("psnr", "std"),
                  ssim_mean=("ssim", "mean"), ssim_sd=("ssim", "std"), mae_mean=("mae", "mean"))
             .reset_index())
    table = table.iloc[np.argsort([order[(f, i)] for f, i in zip(table["family"], table["level_idx"])])]
    table.insert(4, "n_images", len(ids))
    out_csv = Path(a.tables) / "corruption_calibration.csv"
    table.to_csv(out_csv, index=False, lineterminator="\n", float_format="%.4f")
    with pd.option_context("display.width", 140, "display.precision", 3):
        print(table.to_string(index=False))

    # ---- preview grid
    grid_ids = evenly_spaced(val, a.n)
    grid_figure([(i, load224(root, i, t)) for i in grid_ids], suite, conds, Path(a.figures) / "corruption_preview.png")

    # ---- fingerprint
    probe = fingerprint_probe(root, a.splits_dir, a.n_probe)
    try:                       # a non-default probe size cannot be compared with the yaml's fingerprint
        fp = suite.verify(probe) if a.n_probe == FINGERPRINT_PROBE_SIZE else suite.fingerprint(probe)
    except FingerprintMismatch as e:
        sys.exit(f"MISMATCH: {e}")
    print(f"Suite v{suite.version} fingerprint ({len(probe)} probe images): {fp}")
    if a.write_fingerprint:
        text = Path(a.suite).read_text(encoding="utf-8")
        new, n = re.subn(r"(?m)^fingerprint:.*$", f"fingerprint: {fp}", text)
        if n != 1:
            sys.exit("could not find a single 'fingerprint:' line in the suite yaml")
        Path(a.suite).write_bytes(new.encode("utf-8"))
        print(f"Wrote fingerprint into {a.suite}; log it in docs/decisions.md with the design freeze.")
    print(f"Wrote {out_csv} and {Path(a.figures) / 'corruption_preview.png'}")


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
