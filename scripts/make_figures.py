"""Render vector figures and paired error tables from one evaluation split."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.evaluator import REPO, text_sha256
from rgmfa.engine.reports import MODELS, aligned, common_seeds, predictions, read_runs, write_csv
from rgmfa.engine.tables import read_timing


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def calibration_figure(path):
    with (REPO / "results/tables/corruption_calibration.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(5.5, 2.5))
    for family in dict.fromkeys(r["family"] for r in rows):
        levels = sorted((r for r in rows if r["family"] == family), key=lambda r: int(r["level_idx"]))
        ax.plot([int(r["level_idx"])+1 for r in levels], [float(r["ssim_mean"]) for r in levels],
                marker="o", linestyle="--" if levels[0]["group"] == "unseen" else "-",
                label=family.replace("_", " ").capitalize())
    ax.set(xlabel="Severity", xticks=[1, 2, 3], ylabel="Mean SSIM", ylim=(0, 1.04))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False, fontsize=9)
    fig.tight_layout()
    with Path(path).open("xb") as stream:
        fig.savefig(stream, format="pdf", bbox_inches="tight")
    plt.close(fig)


GROUP_STYLE = {"seen": "-", "unseen": "--"}     # unseen = held out of training and selection


def accuracy_figures(runs, out):
    """Severity curves per model with seen (solid) and unseen (dashed) families as separate curves: the
    unseen mean is the primary endpoint, so it is never averaged together with the seen families."""
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7, 4))
    bars, bx = plt.subplots(figsize=(8, 4))
    models = [m for m in MODELS if any(k[0] == m for k in runs)]
    plotted = set()
    for i, model in enumerate(models):
        color = f"C{i}"
        reports = [r for (m, _), r in runs.items() if m == model]
        families = list(dict.fromkeys(c["condition"] for c in reports[0]["conditions"]))
        cells = [c for r in reports for c in r["conditions"]]
        label = model
        for group, style in GROUP_STYLE.items():
            group_cells = [c for c in cells if c["group"] == group]
            if not group_cells:
                continue
            means = [100*np.mean([c["accuracy"] for c in group_cells if c["level_idx"] == s]) for s in range(3)]
            ax.plot([1, 2, 3], means, marker="o", linestyle=style, color=color, label=label)
            label, plotted = None, plotted | {group}            # one legend entry per model
        by_seed = np.array([[100*np.mean([c["accuracy"] for c in r["conditions"] if c["condition"] == f]) for f in families]
                            for r in reports])
        values = by_seed.mean(axis=0)
        bx.errorbar(np.arange(len(families)) + (i - (len(models)-1)/2) * .8 / len(models), values,
                    yerr=[values - by_seed.min(axis=0), by_seed.max(axis=0) - values], fmt="o", markersize=4, color=color,
                    elinewidth=1, label=model)                  # points, so the axis need not start at zero
    ax.set(xlabel="Severity", xticks=[1, 2, 3], ylabel="Mean accuracy over families (%)")
    bx.set(xticks=range(len(families)), xticklabels=[f.replace("_", "\n") for f in families], ylabel="Accuracy (%)")
    handles, _ = ax.get_legend_handles_labels()
    if len(plotted) > 1:
        handles += [Line2D([], [], color="black", linestyle=GROUP_STYLE[g], label=f"{g} families") for g in GROUP_STYLE]
    ax.legend(handles=handles, ncol=min(5, len(handles)), fontsize=8)
    bx.legend(ncol=len(models), fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1), frameon=False)
    bx.grid(axis="y", linewidth=.4, alpha=.6)
    save(fig, out, "severity")
    save(bars, out, "families")


def diagnostic_figures(runs, root, split, model, out):
    seeds = sorted(s for m,s in runs if m == model)
    matrices, weights, distribution = {group: [] for group in GROUP_STYLE}, [], []
    families = None
    for s in seeds:
        r = runs[model,s]
        cells = r["conditions"]
        for group, kept in matrices.items():               # seen and unseen confusion are never pooled
            group_cells = [c["confusion_matrix"] for c in cells if c["group"] == group]
            if group_cells:
                kept.append(np.sum(group_cells, axis=0))
        data = predictions(root, split, (model, s), r)
        families = list(dict.fromkeys(data["conditions"]))
        for signal in ("gates", "agreement"):
            if signal not in data:
                continue
            for cell, samples in zip(cells, data[signal]):
                for i, layer in enumerate(samples.T):
                    distribution.append(dict(model_id=model, seed=s, signal=signal, layer=i+2,
                                             condition=cell["condition"], level_idx=cell["level_idx"],
                                             n_images=len(layer), mean=layer.mean(), sd=layer.std(),
                                             p10=np.percentile(layer, 10), median=np.median(layer),
                                             p90=np.percentile(layer, 90)))
        if "gates" in data:
            weights.append([data["gates"][data["conditions"] == f].mean(axis=(0,1)) for f in families])
    if distribution:
        write_csv(out / "gate_distribution.csv", distribution)
    names = r["class_names"]
    for group, kept in matrices.items():
        if not kept:
            continue
        counts = np.sum(kept, axis=0)
        fractions = counts / np.maximum(1, counts.sum(axis=1, keepdims=True))
        fig, ax = plt.subplots(figsize=(10, 9))
        mapped = ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
               xlabel="Predicted class", ylabel="True class",
               title=f"{model} | {group} corruption families | {len(seeds)} seed(s)")
        ax.tick_params(axis="both", labelsize=7)
        plt.setp(ax.get_xticklabels(), rotation=90)
        fig.colorbar(mapped, ax=ax, shrink=.7, label="Fraction within true class")
        save(fig, out, f"confusion_{group}")
    if weights:
        if len(weights) != len(seeds):
            raise ValueError("Missing gate outputs in some seeds")
        fig, ax = plt.subplots(figsize=(7, 4))
        average = np.mean(weights, axis=0)
        for i in range(3):
            ax.bar(np.arange(len(families))+.24*(i-1), average[:,i], .24, label=f"Layer {i+2}")
        ax.set(xticks=range(len(families)), xticklabels=[f.replace("_", "\n") for f in families],
               ylim=(0,1), ylabel="Mean gate weight", title=model)
        ax.legend()
        save(fig, out, "gates")


OUTCOMES = {"recovered": "Corrected by {0}", "regressed": "Broken by {0}", "both_wrong": "Wrong in {1} and {0}"}


def paired_errors(runs, root, split, model, baseline, out, data_root, suite_path, shown=("haze", 2)):
    shared = common_seeds(runs, model, baseline)
    if not shared or model == baseline:
        return
    examples, counts, per_seed_f1 = [], [], []
    for seed in shared:
        left, right = (predictions(root, split, (m, seed), runs[m,seed]) for m in (model, baseline))
        aligned(left, right)
        target = left["targets"]
        names = left["class_names"]
        deltas = {group: [] for group in GROUP_STYLE}
        for j, (a,b) in enumerate(zip(runs[model,seed]["conditions"], runs[baseline,seed]["conditions"])):
            if a["group"] == "clean":
                continue
            deltas[a["group"]].append([x["f1"]-y["f1"] for x,y in zip(a["per_class"], b["per_class"])])
            good, base = left["predictions"][j] == target, right["predictions"][j] == target
            for group, mask in [("recovered", good & ~base), ("regressed", ~good & base),
                                ("both_wrong", ~good & ~base), ("both_correct", good & base)]:
                ids = np.flatnonzero(mask)
                counts.append(dict(seed=seed, condition=a["condition"], level_idx=a["level_idx"],
                                   outcome=group, count=len(ids), n_images=len(target)))
                if seed == shared[0] and len(ids) and group != "both_correct":
                    i = ids[0]  # NPZ image IDs are sorted by the evaluator.
                    examples.append(dict(seed=seed, condition=a["condition"], level_idx=a["level_idx"],
                                         outcome=group, image_id=left["image_ids"][i], target=names[target[i]],
                                         baseline_prediction=names[right["predictions"][j,i]],
                                         proposed_prediction=names[left["predictions"][j,i]]))
        per_seed_f1.append({group: np.mean(d, axis=0) for group, d in deltas.items() if d})
    write_csv(out / "error_counts.csv", counts)
    fields = ["seed", "condition", "level_idx", "outcome", "image_id", "target", "baseline_prediction", "proposed_prediction"]
    write_csv(out / "error_examples.csv", examples, fields)
    groups = [g for g in GROUP_STYLE if g in per_seed_f1[0]]
    delta = {g: 100*np.mean([seed_delta[g] for seed_delta in per_seed_f1], axis=0) for g in groups}
    order = np.argsort(-delta[groups[-1]])                 # by the unseen change when it is available
    write_csv(out / "per_class_change.csv", [dict(class_name=names[i], **{f"delta_{g}_f1_pp": delta[g][i] for g in groups},
                                                  n_paired_seeds=len(shared)) for i in order])
    if data_root and examples:
        from PIL import Image
        from rgmfa.data.corruptions import EvalSuite
        from rgmfa.data.transforms import ImageTransform
        meta = runs[model,shared[0]]["metadata"]
        if text_sha256(suite_path) != meta["suite"]["sha256"]:   # line-ending independent, as recorded by the evaluator
            raise ValueError("Error grid needs the same suite as the evaluations")
        suite = EvalSuite(suite_path)
        transforms = {c.key: suite.corruption(c) for c in suite.conditions(("seen","unseen"))}
        resize = ImageTransform(size=meta.get("image_size", 224))
        # Fixed rule: the first image ID of each outcome under the condition `shown`, or else under the first condition that has one.
        pool = sorted(examples, key=lambda e: (e["condition"], e["level_idx"]) != tuple(shown))
        selected = [next(e for e in pool if e["outcome"] == g) for g in OUTCOMES if any(e["outcome"] == g for e in pool)]
        fig, axes = plt.subplots(1, len(selected), figsize=(3.5*len(selected), 4.6), squeeze=False)
        for ax, e in zip(axes[0], selected):
            with Image.open(Path(data_root) / e["image_id"]) as im:
                rgb = resize.geometric(im.convert("RGB"))
            ax.imshow(transforms[e["condition"],e["level_idx"]](rgb, e["image_id"]))
            ax.set_title((f"{OUTCOMES[e['outcome']].format(model, baseline)}\n{e['condition']}, level {e['level_idx']+1}\nTrue: {e['target']}\n"
                          f"{baseline}: {e['baseline_prediction']}\n{model}: {e['proposed_prediction']}").replace("_", " "), fontsize=12)
            ax.axis("off")
        save(fig, out, "errors")


def generate(root, split, out, model=None, baseline="B2", data_root=None, efficiency=None,
             suite_path=REPO / "configs/corruptions/eval_suite.yaml", shown=("haze", 2)):
    runs = read_runs(root, split)
    models = {m for m,_ in runs}
    model = model or ("P" if "P" in models else sorted(models)[0])
    if model not in models:
        raise ValueError(f"No {model} evaluations available")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Use a fresh figure directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "figures"
        stage.mkdir()
        accuracy_figures(runs, stage)
        diagnostic_figures(runs, root, split, model, stage)
        paired_errors(runs, root, split, model, baseline, stage, data_root, suite_path, shown)
        if efficiency:
            rows = read_timing(efficiency, runs)
            fig, ax = plt.subplots(figsize=(6,4))
            for r in rows:
                if int(r["batch_size"]) == 1:
                    # Match accuracy to the checkpoint used for timing.
                    report = next(rep for rep in runs.values() if rep["metadata"]["run_id"] == r["run_id"])
                    x, y = float(r["latency_ms_per_image"]), 100*report["summary"]["clean_accuracy"]
                    ax.scatter(x,y)
                    ax.annotate(r["model_id"], (x,y), xytext=(3,3), textcoords="offset points")
            ax.set(xlabel="Batch-one latency (ms/image)", ylabel="Clean accuracy (%)")
            if ax.collections:
                save(fig, stage, "latency")
            else:
                plt.close(fig)
        stage.rename(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--split", choices=["val","test"], default="val")
    p.add_argument("--out", type=Path)
    p.add_argument("--calibration", action="store_true", help="Render TV2's measured SSIM by severity (no model needed)")
    p.add_argument("--model")
    p.add_argument("--baseline", default="B2")
    p.add_argument("--data-root", type=Path, help="Image directory for the illustrated error grid")
    p.add_argument("--error-condition", default="haze", help="Condition of the illustrated errors; the first one available if absent")
    p.add_argument("--error-level", type=int, choices=[1, 2, 3], default=3)
    p.add_argument("--efficiency", type=Path)
    p.add_argument("--suite", type=Path, default=REPO / "configs/corruptions/eval_suite.yaml")
    a = p.parse_args()
    if a.calibration:
        calibration_figure(a.out or REPO / "paper/calibration.pdf")
        return
    out = a.out or REPO / "results" / f"report_{a.split}" / "paper/figures"
    generate(a.runs_dir, a.split, out, a.model, a.baseline, a.data_root, a.efficiency, a.suite,
             (a.error_condition, a.error_level - 1))
    print(out)


if __name__ == "__main__":
    main()
