"""Gate health of a gated run (A2, P) from its evaluator predictions_<split>.npz.

A collapsed gate gives every image the same weights, so it is checked on three things, not on entropy alone:
- mean gate per scale, and the share of images whose largest weight is above 0.9;
- input conditioning: gate_mi = H(mean gate) - mean H(gate), the mutual information between the image and its gate
  (0 when every image gets the same gate; a uniform gate on every image has high entropy but gate_mi 0);
- the paired clean-to-corrupted shift: for the same image, half the L1 distance between its corrupted and clean
  gates (0 = the gate ignores the corruption), plus the signed change per scale.

    python scripts/gate_health.py --run runs/P_seed42
    python scripts/gate_health.py --run runs/A2_seed42 runs/P_seed42 --json results/gate_health_val.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCALES = ("l2", "l3", "l4")


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=-1)


def gate_health(npz_path) -> dict:
    """-> {"summary": {...}, "conditions": [{condition, level_idx, n_images, accuracy, gate_*, shift_*, agreement_*}]}."""
    with np.load(npz_path, allow_pickle=False) as z:
        if "gates" not in z.files:
            raise ValueError(f"{npz_path} has no gates: not a gated model (A2 or P)")
        conditions, levels = [str(c) for c in z["conditions"]], [int(l) for l in z["level_indices"]]
        gates = z["gates"].astype(np.float64)                                  # [conditions, images, 3]
        agreement = z["agreement"].astype(np.float64) if "agreement" in z.files else None
        correct = z["predictions"] == z["targets"][None, :]
    if ("clean", -1) not in zip(conditions, levels):
        raise ValueError(f"{npz_path} has no clean condition to pair the corrupted gates with")
    clean = gates[list(zip(conditions, levels)).index(("clean", -1))]

    def stats(g: np.ndarray) -> dict:
        mean = g.mean(axis=0)
        return {**{f"gate_{s}": float(mean[i]) for i, s in enumerate(SCALES)},
                **{f"gate_sd_{s}": float(g[:, i].std()) for i, s in enumerate(SCALES)},
                "gate_entropy": float(_entropy(g).mean()), "gate_mi": float(_entropy(mean) - _entropy(g).mean()),
                "gate_max_above_0.9": float((g.max(axis=1) > 0.9).mean())}

    rows = []
    for k, (condition, level) in enumerate(zip(conditions, levels)):
        delta = gates[k] - clean                                              # same images, corrupted minus clean
        row = {"condition": condition, "level_idx": level, "n_images": int(gates.shape[1]),
               "accuracy": float(correct[k].mean()), **stats(gates[k]),
               "shift": float(np.abs(delta).sum(axis=1).mean() / 2),
               **{f"shift_{s}": float(delta[:, i].mean()) for i, s in enumerate(SCALES)}}
        if agreement is not None:
            row.update({f"agreement_{s}": float(agreement[k][:, i].mean()) for i, s in enumerate(SCALES)})
        rows.append(row)
    corrupted = [r for r in rows if r["condition"] != "clean"]
    summary = {**stats(gates.reshape(-1, 3)),
               "mean_shift_corrupted": float(np.mean([r["shift"] for r in corrupted])) if corrupted else None,
               "max_shift_corrupted": max((r["shift"] for r in corrupted), default=None)}
    if agreement is not None:
        summary["agreement_sd"] = float(agreement.std())
    return {"npz": str(npz_path), "summary": summary, "conditions": rows}


def _print(result: dict) -> None:
    s = result["summary"]
    print(f"\n== {result['npz']}")
    print("all conditions: mean gate " + " / ".join(f"{s[f'gate_{x}']:.3f}" for x in SCALES) +
          f"  gate_mi {s['gate_mi']:.3f}  entropy {s['gate_entropy']:.3f}  max>0.9 {100 * s['gate_max_above_0.9']:.1f}%"
          f"  shift mean {s['mean_shift_corrupted'] or 0:.3f} max {s['max_shift_corrupted'] or 0:.3f}")
    has_agreement = "agreement_l2" in result["conditions"][0]
    print(f"{'condition':18s} {'acc%':>6s} | {'g_l2':>6s} {'g_l3':>6s} {'g_l4':>6s} {'mi':>6s} | "
          f"{'shift':>6s} {'d_l2':>6s} {'d_l3':>6s} {'d_l4':>6s}" +
          (" | " + " ".join(f"{'a_' + x:>6s}" for x in SCALES) if has_agreement else ""))
    for r in result["conditions"]:
        name = r["condition"] if r["level_idx"] < 0 else f"{r['condition']} L{r['level_idx'] + 1}"
        line = (f"{name:18s} {100 * r['accuracy']:6.2f} | " + " ".join(f"{r[f'gate_{x}']:6.3f}" for x in SCALES) +
                f" {r['gate_mi']:6.3f} | {r['shift']:6.3f} " + " ".join(f"{r[f'shift_{x}']:+6.3f}" for x in SCALES))
        if has_agreement:
            line += " | " + " ".join(f"{r[f'agreement_{x}']:6.3f}" for x in SCALES)
        print(line)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", nargs="+", type=Path, required=True, help="run directories holding predictions_<split>.npz")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--json", type=Path, help="also write the results here")
    args = p.parse_args()
    results = [gate_health(run / f"predictions_{args.split}.npz") for run in args.run]
    for result in results:
        _print(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
