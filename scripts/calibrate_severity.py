"""B0 val accuracy over a grid of severities per SEEN family (seen-level calibration, docs/protocol.md section 2).

Protocol section 2: the seen levels are set so that, at each level L1-L3, the three seen families cost B0 a
similar amount of val accuracy. This script measures that cost over a grid and, with --targets, interpolates
the parameter value that gives each target drop. It is only for placing levels:
- seen families only (unseen families are never scored before the design freeze; protocol section 4);
- a clean-trained model only (B0): a model trained with corruptions would bias the levels toward its training;
- val split only.

The images go through the evaluation path: decode -> resize 256->224 -> corruptions.apply(..., seed of the
suite) -> ImageNet normalise -> fp32 inference, so a grid point equal to a suite level reproduces
scripts/evaluate.py for that condition (up to GPU nondeterminism).

Outputs
    results/tables/severity_calibration_b0.csv   family, param, level, accuracy, macro-F1, drop from clean
    stdout                                       interpolated levels for --targets

Owner: TV2.  Usage:
    python scripts/calibrate_severity.py --run runs/B0_seed42 --targets 5 20 40
    python scripts/calibrate_severity.py --run runs/B0_seed42 --suite-levels   # only the levels in the suite yaml
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.data.corruptions import SEEN, EvalSuite, apply                    # noqa: E402
from rgmfa.data.dataset import RESISC45, resolve_path                         # noqa: E402
from rgmfa.data.transforms import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform  # noqa: E402
from rgmfa.metrics import classification_metrics                              # noqa: E402

PARAM = {"gaussian_noise": "sigma", "gaussian_blur": "sigma", "jpeg": "quality"}
# Severity grows with sigma for noise/blur and as JPEG quality falls.
DIRECTION = {"gaussian_noise": 1, "gaussian_blur": 1, "jpeg": -1}
GRID = {
    "gaussian_noise": [0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05, 0.06, 0.07, 0.08, 0.1, 0.12],
    "gaussian_blur": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0, 3.5],
    "jpeg": [80, 60, 50, 40, 30, 25, 20, 15, 12, 10, 8, 7, 6, 5, 4, 3, 2, 1],
}


def load_images(ds: RESISC45, workers: int) -> np.ndarray:
    """All images of the split, decoded and resized exactly as for evaluation: uint8 N x 224 x 224 x 3."""
    def one(i):
        return ds.transform.geometric(ds.load_image(ds.image_ids[i]))
    with ThreadPoolExecutor(workers) as pool:
        return np.stack(list(pool.map(one, range(len(ds)))))


def predict(model, images: np.ndarray, ids: list[str], family: str | None, level, seed: int,
            device: str, batch: int, pool: ThreadPoolExecutor) -> np.ndarray:
    import torch

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    preds = []
    with torch.inference_mode():
        for s in range(0, len(images), batch):
            chunk = images[s:s + batch]
            if family is not None:
                chunk = np.stack(list(pool.map(lambda j: apply(images[s + j], family, level, ids[s + j], seed),
                                               range(len(chunk)))))
            # Same op order as ImageTransform.normalize (x / 255, - mean, / std) in fp32.
            x = torch.from_numpy(chunk).to(device).permute(0, 3, 1, 2).float().div_(255.0).sub_(mean).div_(std)
            out = model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def interpolate(curve: pd.DataFrame, family: str, target_drop: float):
    """Parameter value whose drop equals target_drop, by linear interpolation between grid points
    (in grid order, mildest first). None if the grid does not reach the target."""
    c = curve.sort_values("level", ascending=DIRECTION[family] > 0)
    lv, dr = c["level"].to_numpy(float), c["drop_pp"].to_numpy(float)
    for i in range(len(c) - 1):
        if dr[i] <= target_drop <= dr[i + 1] and dr[i + 1] > dr[i]:
            return lv[i] + (target_drop - dr[i]) / (dr[i + 1] - dr[i]) * (lv[i + 1] - lv[i])
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default="runs/B0_seed42")
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--suite", default="configs/corruptions/eval_suite.yaml", help="supplies the eval seed")
    p.add_argument("--suite-levels", action="store_true", help="score only the seen levels of --suite")
    p.add_argument("--families", nargs="+", default=list(SEEN))
    p.add_argument("--targets", nargs="*", type=float, default=[], help="target drops from clean, in pp")
    p.add_argument("--out", default="results/tables/severity_calibration_b0.csv")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    a = p.parse_args()

    import torch
    from rgmfa.engine.evaluator import load_checkpoint

    bad = [f for f in a.families if f not in SEEN]
    if bad:
        p.error(f"{bad}: only seen families can be calibrated with a model (protocol sections 2 and 4)")
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    run = resolve_path(a.run)
    model, cfg = load_checkpoint(run / a.checkpoint, device)
    if (cfg.get("train") or {}).get("corruption") or (cfg.get("train") or {}).get("two_view"):
        p.error(f"{run.name} was trained with corruptions; calibrate on the clean-trained baseline (B0) only")
    suite = EvalSuite(resolve_path(a.suite))
    if a.suite_levels:
        grid = {f: list(suite.families[f]["levels"]) for f in a.families}
    else:
        grid = {f: GRID[f] for f in a.families}

    d = cfg.get("data", {})
    ds = RESISC45(d.get("root", "data/raw/NWPU-RESISC45"), "val", d.get("splits_dir", "data/splits"),
                  transform=build_eval_transform(cfg))
    labels = np.asarray(ds.labels)
    t0 = time.time()
    images = load_images(ds, a.workers)
    print(f"{run.name}: {len(ds)} val images loaded in {time.time() - t0:.0f} s; device {device}; seed {suite.seed}")

    rows = []
    with ThreadPoolExecutor(a.workers) as pool:
        def score(family, level):
            pred = predict(model, images, ds.image_ids, family, level, suite.seed, device, a.batch_size, pool)
            m = classification_metrics(labels, pred, 45)
            return 100 * float(np.mean(pred == labels)), 100 * m["macro_f1"]

        clean_acc, clean_f1 = score(None, None)
        rows.append({"family": "clean", "param": "", "level": np.nan, "n_images": len(ds),
                     "accuracy_pct": clean_acc, "macro_f1_pct": clean_f1, "drop_pp": 0.0})
        print(f"clean: {clean_acc:.2f} %")
        for family in a.families:
            for level in grid[family]:
                t1 = time.time()
                acc, f1 = score(family, level)
                rows.append({"family": family, "param": PARAM[family], "level": level, "n_images": len(ds),
                             "accuracy_pct": acc, "macro_f1_pct": f1, "drop_pp": clean_acc - acc})
                print(f"{family:15s} {PARAM[family]}={level:<6} acc {acc:6.2f} %  drop {clean_acc - acc:6.2f} pp"
                      f"  ({time.time() - t1:.0f} s)", flush=True)

    df = pd.DataFrame(rows)
    out = resolve_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n", float_format="%.4f")
    print(f"Wrote {out}")

    if a.targets:
        print(f"\nInterpolated levels (drop from clean {clean_acc:.2f} %):")
        print(f"{'family':15s} " + " ".join(f"{t:>8.1f}pp" for t in a.targets))
        for family in a.families:
            curve = df[df["family"] == family]
            vals = [interpolate(curve, family, t) for t in a.targets]
            print(f"{family:15s} " + " ".join(f"{v:>10.4g}" if v is not None else f"{'n/a':>10s}" for v in vals))


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
