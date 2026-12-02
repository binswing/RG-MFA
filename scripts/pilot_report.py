"""TV4 phase 3: one-seed validation comparison, common errors and handoff gaps.

Only clean and seen corruptions are scored. Missing pilots remain blank. This
renders saved checkpoint-backed reports; it never trains or runs new inference.
"""
import argparse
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
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.evaluator import REPO, file_sha256, load_suite
from rgmfa.engine.reports import predictions, read_runs, write_csv
from rgmfa.metrics import classification_metrics
from scripts import plots

PILOTS = ("B0", "B1", "B2", "P")
ARTIFACTS = ("best.pt", "config.yaml", "meta.json", "log.csv", "eval_val.json",
             "eval_val_conditions.csv", "eval_val_per_class.csv", "predictions_val.npz")
FIELDS = ("model_id", "seed", "status", "epochs_done", "train_fraction", "clean_accuracy_pct",
          "corrupted_seen_accuracy_pct", "clean_macro_f1_pct", "corrupted_seen_macro_f1_pct",
          "accuracy_drop_pp", "seen_accuracy_delta_vs_b0_pp")


def _check_metrics(report):
    def same(actual, expected):
        return isinstance(actual, (int, float)) and np.isfinite(actual) and np.isclose(actual, expected, rtol=1e-8, atol=1e-10)

    for cell in report["conditions"]:
        matrix = np.asarray(cell["confusion_matrix"])
        support, predicted, tp = matrix.sum(axis=1), matrix.sum(axis=0), matrix.diagonal()
        precision = np.divide(tp, predicted, out=np.zeros(len(tp)), where=predicted != 0)
        recall = np.divide(tp, support, out=np.zeros(len(tp)), where=support != 0)
        f1 = np.divide(2 * tp, support + predicted, out=np.zeros(len(tp)), where=support + predicted != 0)
        if not same(cell["accuracy"], tp.sum() / matrix.sum()) or not same(cell["macro_f1"], f1.mean()):
            raise ValueError("Condition Accuracy/Macro-F1 disagrees with confusion counts")
        for i, item in enumerate(cell["per_class"]):
            expected = {"class_id": i, "support": support[i], "predicted_count": predicted[i],
                        "precision": precision[i], "recall": recall[i], "f1": f1[i]}
            if any(not same(item.get(key), value) for key, value in expected.items()):
                raise ValueError("Per-class metrics disagree with confusion counts")
    clean = next(cell for cell in report["conditions"] if cell["group"] == "clean")
    seen = np.mean([cell["accuracy"] for cell in report["conditions"] if cell["group"] == "seen"])
    expected = dict(clean_accuracy=clean["accuracy"], clean_macro_f1=clean["macro_f1"],
                    seen_accuracy=seen, selection_score=.5 * (clean["accuracy"] + seen))
    if any(not same(report["summary"].get(key), value) for key, value in expected.items()):
        raise ValueError("Summary metrics disagree with condition scores")


def _audit(root, model, seed, report):
    run = root / f"{model}_seed{seed}"
    meta = report["metadata"]
    if not meta.get("checkpoint_inference") or not re.fullmatch(r"[0-9a-f]{64}", meta.get("checkpoint_sha256") or ""):
        raise ValueError(f"{run}: pilot needs checkpoint-backed validation provenance")
    plots._validated(report)
    _check_metrics(report)
    current = {"suite": REPO / "configs/corruptions/eval_suite.yaml",
               "classes": REPO / "data/splits/classes.txt", "split_list": REPO / "data/splits/val.txt"}
    accepted = {key: {file_sha256(path)} for key, path in current.items()}
    # Linux molab and Windows checkouts differ only in YAML line endings.
    suite_lf = current["suite"].read_bytes().replace(b"\r\n", b"\n")
    accepted["suite"].update(hashlib.sha256(value).hexdigest() for value in (suite_lf, suite_lf.replace(b"\n", b"\r\n")))
    if (report["suite_version"] != load_suite(current["suite"])["version"]
        or report["class_names"] != current["classes"].read_text(encoding="utf-8").splitlines()
        or any(meta[key]["sha256"] not in accepted[key] for key in current)):
        raise ValueError(f"{run}: evaluation differs from the current validation protocol")
    missing = [f"{run.name}/{name}" for name in ARTIFACTS if not (run / name).is_file()]
    checks = {"eval_report_sha256": file_sha256(run / "eval_val.json"),
              "checkpoint_sha256": meta["checkpoint_sha256"], "weights_verified_locally": False,
              "paired_predictions_verified_locally": False}
    if (run / "best.pt").is_file():
        if file_sha256(run / "best.pt") != meta["checkpoint_sha256"]:
            raise ValueError(f"{run}: checkpoint digest differs from evaluation")
        checks["weights_verified_locally"] = True
    if (run / "predictions_val.npz").is_file():
        if not re.fullmatch(r"[0-9a-f]{64}", report.get("paired_predictions_sha256") or ""):
            raise ValueError(f"{run}: paired prediction digest is missing")
        arrays = predictions(root, "val", (model, seed), report)
        for cell, predicted in zip(report["conditions"], arrays["predictions"]):
            recomputed = classification_metrics(arrays["targets"], predicted, len(report["class_names"]))
            if recomputed["confusion_matrix"] != cell["confusion_matrix"]:
                raise ValueError(f"{run}: paired predictions disagree with saved confusion counts")
        checks["paired_predictions_verified_locally"] = True
    for name in ("config.yaml", "meta.json"):
        expected = (meta.get(name) or {}).get("sha256")
        if expected and (run / name).is_file() and file_sha256(run / name) != expected:
            raise ValueError(f"{run}: {name} differs from the evaluated training record")
    return missing, checks


def _errors(model, seed, report):
    names, cells = report["class_names"], report["conditions"]
    pairs, classes = [], []
    for group in ("clean", "seen"):
        selected = [cell for cell in cells if cell["group"] == group]
        matrix = np.sum([cell["confusion_matrix"] for cell in selected], axis=0)
        errors = int(matrix.sum() - matrix.trace())
        off_diagonal = [(int(matrix[i, j]), i, j) for i in range(len(names)) for j in range(len(names))
                        if i != j and matrix[i, j] > 0]
        for count, truth, prediction in sorted(off_diagonal, key=lambda row: (-row[0], row[1], row[2]))[:10]:
            pairs.append(dict(model_id=model, seed=seed, group=group, n_conditions=len(selected),
                              true_class_id=truth, true_class=names[truth], predicted_class_id=prediction,
                              predicted_class=names[prediction], error_count=count,
                              fraction_of_errors_pct=100 * count / errors,
                              true_class_rate_pct=100 * count / matrix[truth].sum()))
    clean = next(cell for cell in cells if cell["group"] == "clean")
    seen = [cell for cell in cells if cell["group"] == "seen"]
    for i, name in enumerate(names):
        item = clean["per_class"][i]
        f1 = np.mean([cell["per_class"][i]["f1"] for cell in seen])
        recall = np.mean([cell["per_class"][i]["recall"] for cell in seen])
        classes.append(dict(model_id=model, seed=seed, class_id=i, class_name=name, support=item["support"],
                            clean_f1_pct=100 * item["f1"], mean_seen_f1_pct=100 * f1,
                            f1_drop_pp=100 * (item["f1"] - f1), clean_recall_pct=100 * item["recall"],
                            mean_seen_recall_pct=100 * recall))
    return pairs, sorted(classes, key=lambda row: (-row["f1_drop_pp"], row["class_id"]))


def _comparison_figure(rows, figures, metrics, name, ylabel):
    available = [row for row in rows if row["status"] == "available"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(available))
    for offset, (metric, label) in zip((-.2, .2), metrics):
        bars = ax.bar(x + offset, [row[metric] for row in available], width=.4, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    ax.set(xticks=x, xticklabels=[row["model_id"] for row in available], ylabel=ylabel, ylim=(0, 102),
           title=f"Validation pilot | seed {available[0]['seed']} | available models only")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    plots._save(fig, figures, name)


def generate(root, out, seed=42):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a fresh pilot report directory: {out}")
    runs = read_runs(root, "val")
    selected = {model: runs[model, seed] for model in PILOTS if (model, seed) in runs}
    if not selected:
        raise ValueError(f"No B0/B1/B2/P validation reports for seed {seed}")
    rows, pairs, classes, missing_artifacts, provenance = [], [], [], [], {}
    baseline = selected.get("B0", {}).get("summary", {}).get("seen_accuracy")
    for model in PILOTS:
        run = root / f"{model}_seed{seed}"
        row = dict.fromkeys(FIELDS)
        row.update(model_id=model, seed=seed, status="pending_evaluation")
        if model not in selected:
            missing_artifacts.extend(f"{run.name}/{name}" for name in ARTIFACTS)
            rows.append(row)
            continue
        report = selected[model]
        missing, checks = _audit(root, model, seed, report)
        missing_artifacts.extend(missing)
        provenance[run.name] = checks
        summary = report["summary"]
        seen = [cell for cell in report["conditions"] if cell["group"] == "seen"]
        meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").is_file() else {}
        cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").is_file() else {}
        checks.update(selection_suite_version=(meta.get("eval_suite") or {}).get("version"),
                      evaluation_suite_version=report["suite_version"])
        row.update(status="available", epochs_done=meta.get("epochs_done"),
                   train_fraction=(cfg or {}).get("data", {}).get("train_fraction"),
                   clean_accuracy_pct=100 * summary["clean_accuracy"],
                   corrupted_seen_accuracy_pct=100 * summary["seen_accuracy"],
                   clean_macro_f1_pct=100 * summary["clean_macro_f1"],
                   corrupted_seen_macro_f1_pct=100 * np.mean([cell["macro_f1"] for cell in seen]),
                   accuracy_drop_pp=100 * (summary["clean_accuracy"] - summary["seen_accuracy"]),
                   seen_accuracy_delta_vs_b0_pp=None if baseline is None else 100 * (summary["seen_accuracy"] - baseline))
        rows.append(row)
        error_pairs, class_rows = _errors(model, seed, report)
        pairs.extend(error_pairs)
        classes.extend(class_rows)
    missing_models = [model for model in PILOTS if model not in selected]
    status = dict(status="waiting_for_handoff" if missing_artifacts else "ready", seed=seed,
                  scope="validation_clean_and_seen_only", available_models=list(selected), missing_models=missing_models,
                  missing_artifacts=missing_artifacts, provenance=provenance,
                  evidence="Saved checkpoint-backed validation reports; no fresh inference in this export",
                  metric_definition="Corrupted = equal mean of nine seen family/severity conditions; Macro-F1 averages all fixed classes",
                  limits=["Single seed: no between-seed SD or final superiority claim",
                          "Seen confusion counts repeat the same images across nine conditions",
                          "Image-specific/paired error analysis requires the verified prediction NPZ",
                          "The v2 seen levels were calibrated on an earlier B0 checkpoint; these are seen-validation comparisons"])
    for run_id, checks in provenance.items():
        before, after = checks["selection_suite_version"], checks["evaluation_suite_version"]
        if before is not None and before != after:
            status["limits"].append(f"{run_id}: epoch selected under v{before}, evaluated under v{after}")
    status["missing_teammate_inputs"] = [item for item in missing_artifacts if Path(item).name in ARTIFACTS[:4]]
    status["pending_tv4_outputs"] = [item for item in missing_artifacts if Path(item).name in ARTIFACTS[4:]]
    lines = ["# TV4 phase-3 validation pilot", "", f"Status: **{status['status']}**. Seed: {seed}.", "",
             "| Model | Status | Clean Acc. (%) | Corrupted seen Acc. (%) | Clean Macro-F1 (%) | Seen Macro-F1 (%) |",
             "|---|---|---:|---:|---:|---:|"]
    for row in rows:
        values = ["pending" if row[key] is None else f"{row[key]:.4f}" for key in FIELDS[5:9]]
        lines.append("| " + " | ".join([row["model_id"], row["status"], *values]) + " |")
    lines += ["", "Corrupted denotes seen conditions only. Pending cells are not zero scores.", "",
              "## Common observed errors", ""]
    for model in selected:
        for group in ("clean", "seen"):
            top = next((row for row in pairs if row["model_id"] == model and row["group"] == group), None)
            if top:
                lines.append(f"- {model}, {group}: {top['true_class']} -> {top['predicted_class']}, "
                             f"{top['error_count']} errors ({top['true_class_rate_pct']:.2f}% of true-class evaluations).")
    lines += ["", "## Interpretation limits", "", *["- " + text for text in status["limits"]], "",
              "These count-based observations do not establish the visual cause of an error."]
    handoff = ["# Inputs needed to continue TV4 phase 3", "",
               "TV3 supplies pilot checkpoints plus resolved configs, training metadata and logs. TV4 scores the checkpoints.",
               "If evaluation was already run, share its JSON/CSV/paired NPZ too; their hashes must match eval_val.json.",
               "Use the team's private DL-261/rgmfa-runs repository and grant the evaluation account read access.",
               "Do not paste access tokens into repository files or the report.", "",
               "## Missing teammate inputs", "",
               *["- `" + item + "`" for item in status["missing_teammate_inputs"]], "",
               "## Evaluation outputs to produce or retrieve", "",
               *["- `" + item + "`" for item in status["pending_tv4_outputs"]]]
    if not missing_artifacts:
        handoff += ["No required artifacts are missing locally."]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / "pilot"
        stage.mkdir()
        tables, figures = stage / "tables", stage / "figures"
        figures.mkdir()
        write_csv(tables / "pilot_comparison.csv", rows, FIELDS)
        write_csv(tables / "common_confusions.csv", pairs, ["model_id", "seed", "group", "n_conditions",
                  "true_class_id", "true_class", "predicted_class_id", "predicted_class", "error_count",
                  "fraction_of_errors_pct", "true_class_rate_pct"])
        write_csv(tables / "class_degradation.csv", classes)
        for model in selected:
            plots.generate(root / f"{model}_seed{seed}", stage / "runs" / f"{model}_seed{seed}")
        _comparison_figure(rows, figures, [("clean_accuracy_pct", "Clean"),
                           ("corrupted_seen_accuracy_pct", "Corrupted (seen)")], "pilot_accuracy", "Accuracy (%)")
        _comparison_figure(rows, figures, [("clean_macro_f1_pct", "Clean"),
                           ("corrupted_seen_macro_f1_pct", "Corrupted (seen)")], "pilot_macro_f1", "Macro-F1 (%)")
        (stage / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (stage / "pilot_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (stage / "handoff_needed.md").write_text("\n".join(handoff) + "\n", encoding="utf-8")
        shutil.copytree(stage, out, copy_function=shutil.copyfile)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        status = generate(args.runs_dir, args.out, args.seed)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"{args.out}: {status['status']}; missing models: {', '.join(status['missing_models']) or 'none'}")


if __name__ == "__main__":
    main()
