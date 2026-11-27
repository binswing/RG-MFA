"""Model-free calibration of the UNSEEN corruption levels (docs/protocol.md section 2).

No model may be scored on an unseen family before the design freeze (protocol section 4), so the unseen levels
are matched on image statistics only. For each unseen family and each level L1-L3, the chosen level is the
candidate whose mean SSIM to the clean image equals the mean SSIM of the three SEEN families at that level
(seen levels read from the suite yaml, which are themselves calibrated on B0's val accuracy by
scripts/calibrate_severity.py). The images are the same evenly spaced val images as scripts/preview_corruptions.py.

Why SSIM and not PSNR: a uniform haze veil mostly shifts intensity toward the airlight. PSNR punishes that
offset heavily although little structure is lost, so PSNR-matched haze is almost invisible. SSIM compares
local structure and contrast. One criterion is used for every unseen family; PSNR is reported next to it
(--criterion psnr shows what PSNR matching would choose).

Outputs
    results/tables/unseen_calibration.csv   seen levels + every unseen candidate: PSNR/SSIM means, chosen level
    stdout                                  seen targets per level and the chosen unseen levels

Owner: TV2.  Usage:
    python scripts/calibrate_unseen.py
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# Keep torch out of this module: spawned workers re-import it, and on Windows each torch import commits
# about 1.2 GB (docs/tv3-phase2.md finding 1). So no rgmfa.data.dataset import here.
from rgmfa.data.corruptions import EvalSuite                    # noqa: E402
from rgmfa.data.splits import read_split                        # noqa: E402


def resolve_path(p) -> Path:
    """As rgmfa.data.dataset.resolve_path: absolute or existing relative to the CWD, else relative to the repo."""
    p = Path(p)
    return p if p.is_absolute() or p.exists() else REPO / p

# Candidate levels per unseen family, mildest first. motion_blur takes an integer PSF length.
GRID = {
    "motion_blur": list(range(3, 19)),
    "haze": [round(float(v), 2) for v in np.arange(0.02, 0.705, 0.01)],
}


def evenly_spaced(ids: list[str], k: int) -> list[str]:
    """Same selection as scripts/preview_corruptions.py, so both tables describe the same images."""
    ids = sorted(ids)
    return [ids[int(i)] for i in np.linspace(0, len(ids) - 1, min(k, len(ids)))]


def score_image(task) -> list[dict]:
    """One val image x every condition: PSNR and SSIM against the clean 224x224 image (runs in a worker)."""
    root, image_id, conditions, seed = task
    from PIL import Image
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    from rgmfa.data.corruptions import apply
    from rgmfa.data.transforms import build_eval_transform

    with Image.open(Path(root) / image_id) as im:
        x = build_eval_transform({}).geometric(im.convert("RGB"))
    rows = []
    for family, level in conditions:
        y = apply(x, family, level, image_id, seed)
        mse = np.mean((x.astype(np.float64) - y) ** 2)
        rows.append({"family": family, "level": level,
                     "psnr": peak_signal_noise_ratio(x, y, data_range=255) if mse > 0 else np.inf,
                     "ssim": structural_similarity(x, y, channel_axis=-1, data_range=255)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml")
    p.add_argument("--criterion", choices=["ssim", "psnr"], default="ssim")
    p.add_argument("--n-stats", type=int, default=450, help="val images (evenly spaced), as preview_corruptions.py")
    p.add_argument("--root", default="data/raw/NWPU-RESISC45")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--out", default="results/tables/unseen_calibration.csv")
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    a = p.parse_args()

    suite = EvalSuite(resolve_path(a.suite))
    seen = suite.conditions(("seen",))
    unseen_families = [f for f, s in suite.families.items() if s["group"] == "unseen"]
    missing = [f for f in unseen_families if f not in GRID]
    if missing:
        sys.exit(f"no candidate grid for unseen families {missing}: add them to GRID")
    conditions = [(c.family, c.level) for c in seen] + [(f, lv) for f in unseen_families for lv in GRID[f]]

    ids = evenly_spaced(read_split(resolve_path(a.splits_dir), "val"), a.n_stats)
    root = str(resolve_path(a.root))
    print(f"PSNR/SSIM over {len(ids)} val images x {len(conditions)} conditions ({a.workers} workers) ...", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for rs in pool.map(score_image, [(root, i, conditions, suite.seed) for i in ids], chunksize=4)
                for r in rs]
    df = (pd.DataFrame(rows).replace(np.inf, np.nan)
          .groupby(["family", "level"], sort=False)
          .agg(psnr_mean=("psnr", "mean"), ssim_mean=("ssim", "mean")).reset_index())
    df.insert(2, "n_images", len(ids))
    df.insert(1, "group", ["seen" if f in {c.family for c in seen} else "unseen" for f in df["family"]])
    seen_idx = {(c.family, float(c.level)): c.level_idx for c in seen}
    df["level_idx"] = pd.array([seen_idx.get((f, float(lv))) for f, lv in zip(df["family"], df["level"])],
                               dtype="Int64")
    df["selected"] = pd.Series([""] * len(df), dtype=object)

    # Seen targets per level: mean (and range) over the seen families at that level.
    metric = f"{a.criterion}_mean"
    targets = []
    for i in range(3):
        lv = df[df["level_idx"] == i]
        if len(lv) != len({c.family for c in seen}):
            sys.exit(f"expected one row per seen family at L{i + 1}, got {len(lv)}")
        targets.append({"level_idx": i, "target": lv[metric].mean(),
                        "ssim_min": lv["ssim_mean"].min(), "ssim_max": lv["ssim_mean"].max(),
                        "psnr_min": lv["psnr_mean"].min(), "psnr_max": lv["psnr_mean"].max()})

    print(f"\nSeen targets ({a.criterion.upper()}, mean of the seen families at each level):")
    for t in targets:
        print(f"  L{t['level_idx'] + 1}: {t['target']:.4f}   seen SSIM {t['ssim_min']:.3f}-{t['ssim_max']:.3f}, "
              f"PSNR {t['psnr_min']:.2f}-{t['psnr_max']:.2f} dB")

    print(f"\nChosen unseen levels (candidate closest to the seen {a.criterion.upper()} mean):")
    for family in unseen_families:
        cand = df[df["family"] == family]
        chosen = []
        for t in targets:
            idx = (cand[metric] - t["target"]).abs().idxmin()
            r = df.loc[idx]
            chosen.append(r["level"])
            df.loc[idx, "selected"] = (df.loc[idx, "selected"] + f"L{t['level_idx'] + 1}").strip()
            in_ssim = t["ssim_min"] <= r["ssim_mean"] <= t["ssim_max"]
            in_psnr = t["psnr_min"] <= r["psnr_mean"] <= t["psnr_max"]
            print(f"  {family:12s} L{t['level_idx'] + 1}: level {r['level']:<5g} {a.criterion.upper()} target "
                  f"{t['target']:.3f} | SSIM {r['ssim_mean']:.3f} (in seen range: {in_ssim}) | "
                  f"PSNR {r['psnr_mean']:.2f} dB (in seen range: {in_psnr})")
        if len(set(chosen)) < 3:
            print(f"  WARNING: {family} levels {chosen} are not distinct; refine GRID")
        print(f"  -> {family}: levels [{', '.join(f'{float(v):g}' for v in chosen)}]   "
              f"(yaml now: {suite.families[family]['levels']})")

    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n", float_format="%.4f")
    print(f"\nWrote {out}")


if __name__ == "__main__":  # required on Windows (ProcessPoolExecutor uses spawn)
    main()
