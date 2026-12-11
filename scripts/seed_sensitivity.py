"""How far does a paired comparison depend on the training seeds? Exploratory, next to the frozen rule of scripts/stats.py.

    python scripts/seed_sensitivity.py --split test --pairs P:B2 P:A2 P:B1 --out results/test/seed_sensitivity.csv
    python scripts/seed_sensitivity.py --agreement results/test/analysis/gate_distribution.csv --out results/test/agreement_check.csv

stats.py resamples images and keeps the three seeds fixed (protocol section 5), so its interval says how sure the result is
for these trained models. This script adds the difference at every seed and an interval that resamples the seeds too, which
says how sure it would be for newly trained ones. With three seeds that interval is rough.

--agreement evaluates the agreement check of protocol section 5 (threshold 0.015).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.reports import aligned, common_seeds, predictions, read_runs, write_csv

THRESHOLD = 0.015                                                        # protocol section 5, 2026-12-11


def differences(runs, root, split, a, b):
    """{seed: {(condition, level_idx): per-image difference in correctness, in pp}} and the group of each condition."""
    out, groups = {}, {}
    for seed in common_seeds(runs, a, b):
        left, right = (predictions(root, split, (m, seed), runs[m, seed]) for m in (a, b))
        aligned(left, right)
        delta = 100 * ((left["predictions"] == left["targets"]).astype(float) - (right["predictions"] == right["targets"]))
        cells = runs[a, seed]["conditions"]
        groups = {(c["condition"], c["level_idx"]): c["group"] for c in cells}
        out[seed] = dict(zip(groups, delta, strict=True))
    if not out:
        raise ValueError(f"{a} and {b} share no seed")
    return out, groups


def summarise(a, b, scope, per_seed, n_boot, rng):
    """One row: `per_seed` is seeds x images, already averaged over the conditions of `scope`."""
    seeds, images = per_seed.shape
    mean_image = per_seed.mean(0)
    fixed, both = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(images, size=images)
        fixed[i] = mean_image[idx].mean()
        both[i] = per_seed[rng.integers(seeds, size=seeds)].mean(0)[idx].mean()
    by_seed = per_seed.mean(1)
    lo, hi = np.percentile(fixed, [2.5, 97.5])
    lo2, hi2 = np.percentile(both, [2.5, 97.5])
    return dict(a=a, b=b, scope=scope, delta_pp=by_seed.mean(), sd_over_seeds_pp=by_seed.std(ddof=1) if seeds > 1 else None,
                seeds_where_a_is_better=int((by_seed > 0).sum()), n_seeds=seeds,
                delta_per_seed_pp=" ".join(f"{d:+.3f}" for d in by_seed), images_ci_low=lo, images_ci_high=hi,
                images_and_seeds_ci_low=lo2, images_and_seeds_ci_high=hi2)


def compare(root, split, pairs, n_boot=10000, seed=2026):
    runs, rows = read_runs(root, split), []
    for a, b in pairs:
        deltas, groups = differences(runs, root, split, a, b)
        scopes = {g: [k for k, v in groups.items() if v == g] for g in ("unseen", "seen") if g in groups.values()}
        scopes |= {f: [k for k in groups if k[0] == f] for f in dict.fromkeys(k[0] for k, v in groups.items() if v == "unseen")}
        for scope, keys in scopes.items():
            per_seed = np.stack([np.mean([by[k] for k in keys], axis=0) for by in deltas.values()])
            rows.append(summarise(a, b, scope, per_seed, n_boot, np.random.default_rng(seed)))
    return rows


def agreement_check(path):
    """Change of P's mean agreement against clean per family and layer, averaged over levels and seeds."""
    means = defaultdict(dict)
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["model_id"] == "P" and row["signal"] == "agreement":
                means[row["condition"], row["layer"]][int(row["seed"]), int(row["level_idx"])] = float(row["mean"])
    rows = []
    for (family, layer), cells in means.items():
        if family == "clean":
            continue
        clean = means["clean", layer]
        change = float(np.mean([value - clean[seed, -1] for (seed, _), value in cells.items()]))
        rows.append(dict(family=family, layer=layer, clean_mean=float(np.mean(list(clean.values()))), change=change,
                         reaches_threshold=abs(change) >= THRESHOLD))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--pairs", nargs="+", default=["P:B2", "P:A2"], help="A:B means A minus B")
    p.add_argument("--agreement", type=Path, help="gate_distribution.csv of make_figures.py: run the agreement check instead")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--out", type=Path, required=True, help="CSV file to create (must not exist)")
    a = p.parse_args()
    rows = agreement_check(a.agreement) if a.agreement else \
        compare(a.runs_dir, a.split, [pair.split(":") for pair in a.pairs], a.n_boot)
    write_csv(a.out, rows)
    print(a.out)


if __name__ == "__main__":
    main()
