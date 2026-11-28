"""TV4 phase 2: export validation CSVs, confusion matrices and severity figures.

Uses the saved eval_val.json counts; no training, checkpoint or paired NPZ is
needed. The source suite version and checkpoint provenance remain unchanged.

Single-run inspection only. The paper's tables and figures come from
scripts/aggregate_results.py and scripts/make_figures.py, which combine all runs,
check that they share one protocol and average over seeds.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.reports import write_csv


def _validated(report):
    names, cells = report["class_names"], report["conditions"]
    if (report.get("scope") != "clean_and_seen" or not report.get("suite_complete")
        or report.get("metadata", {}).get("split") != "val"):
        raise ValueError("Phase 2 needs a complete clean/seen validation report")
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected unique class names")
    keys, families, matrices = set(), {}, []
    for cell in cells:
        family, level, group = cell["condition"], cell["level_idx"], cell["group"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", family):
            raise ValueError("Invalid condition name")
        if (family, level) in keys:
            raise ValueError("Duplicate condition")
        keys.add((family, level))
        if family == "clean":
            if level != -1 or group != "clean":
                raise ValueError("Invalid clean condition")
        elif group != "seen" or level not in (0, 1, 2):
            raise ValueError("Phase 2 plots only the three seen severities")
        else:
            families.setdefault(family, set()).add(level)
        matrix = np.asarray(cell["confusion_matrix"])
        if (matrix.shape != (len(names), len(names)) or matrix.dtype.kind not in "iu"
            or np.any(matrix < 0) or matrix.sum() != cell["n_samples"] or matrix.sum() == 0):
            raise ValueError("Invalid confusion counts or sample total")
        if len(cell["per_class"]) != len(names):
            raise ValueError("Missing per-class metrics")
        for metric in ("accuracy", "macro_f1"):
            if not np.isfinite(cell[metric]) or not 0 <= cell[metric] <= 1:
                raise ValueError("Metrics must be finite fractions in [0, 1]")
        if not np.isclose(matrix.trace() / matrix.sum(), cell["accuracy"]):
            raise ValueError("Accuracy does not match confusion counts")
        matrices.append(matrix)
    if (("clean", -1) not in keys or len(families) != 3 or len(cells) != 10
        or any(levels != {0, 1, 2} for levels in families.values())):
        raise ValueError("Expected clean plus three seen families at three levels")
    return names, cells, matrices


def _save(fig, directory, name):
    fig.tight_layout()
    try:
        fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")
        fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    finally:
        plt.close(fig)


def _confusion_figure(matrix, names, directory, name, title):
    fractions = np.divide(matrix, matrix.sum(axis=1, keepdims=True),
                          out=np.zeros(matrix.shape, dtype=float),
                          where=matrix.sum(axis=1, keepdims=True) != 0)
    fig, ax = plt.subplots(figsize=(10, 9))
    mapped = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=names, yticklabels=names, xlabel="Predicted class", ylabel="True class", title=title)
    ax.tick_params(axis="both", labelsize=7)
    plt.setp(ax.get_xticklabels(), rotation=90)
    fig.colorbar(mapped, ax=ax, shrink=.7, label="Fraction within true class")
    _save(fig, directory, name)


def generate(run, out):
    """Publish a fresh phase-2 bundle from one immutable saved validation report."""
    run, out = Path(run), Path(out)
    if out.exists():
        raise FileExistsError(f"Use a fresh output directory: {out}")
    source = run / "eval_val.json"
    source_bytes = source.read_bytes()
    report = json.loads(source_bytes)
    names, cells, matrices = _validated(report)
    meta = report["metadata"]
    run_id = meta.get("run_id", run.name)
    title = f"{run_id} | validation | suite v{report['suite_version']}"
    if meta.get("data_kind") != "real":
        title += " | SYNTHETIC CHECK"
    clean_index = next(i for i, cell in enumerate(cells) if cell["group"] == "clean")
    seen_matrix = np.sum([matrix for cell, matrix in zip(cells, matrices) if cell["group"] == "seen"], axis=0)
    condition_rows, class_rows = [], []
    for cell in cells:
        key = {"condition": cell["condition"], "group": cell["group"], "level_idx": cell["level_idx"],
               "severity": "" if cell["group"] == "clean" else cell["level_idx"] + 1}
        condition_rows.append({**key, "n_samples": cell["n_samples"],
                               "accuracy_pct": 100 * cell["accuracy"], "macro_f1_pct": 100 * cell["macro_f1"]})
        for item in cell["per_class"]:
            class_rows.append({**key, "class_id": item["class_id"], "class_name": names[item["class_id"]],
                               "support": item["support"],
                               **{metric + "_pct": 100 * item[metric] for metric in ("precision", "recall", "f1")}})
    severity_rows = []
    for level in range(3):
        selected = [cell for cell in cells if cell["group"] == "seen" and cell["level_idx"] == level]
        severity_rows.append({"severity": level + 1, "n_conditions": len(selected),
                              "mean_accuracy_pct": 100 * np.mean([cell["accuracy"] for cell in selected]),
                              "mean_macro_f1_pct": 100 * np.mean([cell["macro_f1"] for cell in selected])})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "report"
        tables, figures = stage / "tables", stage / "figures"
        tables.mkdir(parents=True)
        figures.mkdir()
        write_csv(tables / "conditions.csv", condition_rows)
        write_csv(tables / "per_class.csv", class_rows)
        write_csv(tables / "severity.csv", severity_rows)
        for cell, matrix in [*zip(cells, matrices), ({"condition": "seen", "level_idx": -1}, seen_matrix)]:
            name = cell["condition"] + (f"_L{cell['level_idx'] + 1}" if cell["level_idx"] >= 0 else "")
            with (tables / f"confusion_{name}.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["true_class", *names])
                writer.writerows([name, *row] for name, row in zip(names, matrix.tolist()))
        provenance = {"operation": "render_saved_validation_report", "source_report": source.name,
                      "source_report_sha256": hashlib.sha256(source_bytes).hexdigest(),
                      "suite_version": report["suite_version"], "scope": report["scope"],
                      "summary": report["summary"], "metadata": meta,
                      "units": {"csv_scores": "percent", "summary_scores": "fraction"},
                      "confusion_orientation": "rows=true, columns=predicted",
                      "seen_confusion": "sum of the nine seen conditions; not independent images",
                      "severity_mean": "equal weight for each of the three seen families"}
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        _confusion_figure(matrices[clean_index], names, figures, "confusion_clean", title + "\nClean")
        _confusion_figure(seen_matrix, names, figures, "confusion_seen", title + "\nNine seen conditions pooled")
        fig, ax = plt.subplots(figsize=(7, 4))
        for family in dict.fromkeys(cell["condition"] for cell in cells if cell["group"] == "seen"):
            selected = sorted((cell for cell in cells if cell["condition"] == family), key=lambda cell: cell["level_idx"])
            ax.plot([cell["level_idx"] + 1 for cell in selected], [100 * cell["accuracy"] for cell in selected],
                    marker="o", label=family.replace("_", " "))
        ax.axhline(100 * cells[clean_index]["accuracy"], color="gray", linestyle="--", label="clean")
        ax.set(xlabel="Severity", xticks=[1, 2, 3], ylabel="Accuracy (%)", ylim=(0, 102), title=title)
        ax.legend(fontsize=9)
        _save(fig, figures, "severity")
        # A rename retains tempfile's private Windows ACL; new copies inherit the destination ACL.
        shutil.copytree(stage, out, copy_function=shutil.copyfile)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Run containing eval_val.json")
    parser.add_argument("--out", type=Path, required=True, help="Fresh phase-2 report directory")
    args = parser.parse_args()
    try:
        print(generate(args.run, args.out))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
