"""Paired bootstrap confidence intervals and exact, per-condition McNemar tests."""
import numpy as np
from scipy.stats import binomtest

from rgmfa.engine.reports import aligned, common_seeds, predictions, read_runs


def compare(root, split, a, b, n_boot=10000, bootstrap_seed=2026):
    if n_boot < 2 or a == b:
        raise ValueError("Choose distinct models and at least two bootstrap draws")
    runs = read_runs(root, split)
    seeds = common_seeds(runs, a, b)
    if not seeds:
        raise ValueError(f"No shared training seeds for {a} and {b}")
    group = "unseen" if split == "test" else "seen"
    deltas, clean, mcnemar = [], [], []
    reference = None
    for seed in seeds:
        key = (a, seed)
        left = predictions(root, split, key, runs[key])
        right = predictions(root, split, (b, seed), runs[b, seed])
        aligned(left, right)
        if reference is not None:
            aligned(reference, left)
        reference = left
        ok_a = left["predictions"] == left["targets"]
        ok_b = right["predictions"] == right["targets"]
        cells = runs[key]["conditions"]
        mask = [cell["group"] == group for cell in cells]
        if not any(mask):
            raise ValueError(f"Missing {group} conditions")
        difference = ok_a.astype(float) - ok_b
        deltas.append(difference[mask].mean(axis=0))
        clean.append(float(100 * difference[0].mean()))
        for cell, first, second in zip(cells, ok_a, ok_b):
            wins, losses = int(sum(first & ~second)), int(sum(second & ~first))
            p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
            mcnemar.append(dict(seed=seed, condition=cell["condition"], level_idx=cell["level_idx"],
                                a_only=wins, b_only=losses, p_two_sided=float(p)))
    # Averaging before resampling retains all conditions and seeds of one image together.
    image_delta = 100 * np.mean(deltas, axis=0)
    rng = np.random.default_rng(bootstrap_seed)
    draws = np.empty(n_boot)
    for i in range(0, n_boot, 64):
        chunk = draws[i:i + 64]
        idx = rng.integers(len(image_delta), size=(len(chunk), len(image_delta)))
        chunk[:] = image_delta[idx].mean(axis=1)
    bounds = np.percentile(draws, [2.5, 97.5]).tolist()
    delta = float(image_delta.mean())
    result = dict(a=a, b=b, split=split, endpoint=group, seeds=seeds, n_images=len(image_delta),
                  delta_pp=delta, ci95_pp=bounds, clean_delta_pp=float(np.mean(clean)),
                  n_boot=n_boot, bootstrap_seed=bootstrap_seed, mcnemar_by_seed_condition=mcnemar)
    if split == "test" and a == "P" and b in ("B2", "A2"):
        result["primary_hypothesis_supported"] = delta > 0 and bounds[0] > 0
        if b == "B2":
            result["clean_guardrail_met"] = result["clean_delta_pp"] >= -1
    return result
