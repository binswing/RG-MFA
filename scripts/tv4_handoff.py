"""Package TV4's independent validation as primary, retaining TV3 training provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.evaluator import REPO, file_sha256
from rgmfa.engine.reports import aligned, predictions, write_csv
from scripts import make_figures, pilot_report

EVALUATION_FILES = ("best.pt", "eval_val.json", "eval_val_conditions.csv", "eval_val_per_class.csv", "predictions_val.npz")
TRAINING_FILES = ("config.yaml", "meta.json", "log.csv")


def prepare(source, reference, runs_out, out, data_root=None):
    source, reference, runs_out, out = map(Path, (source, reference, runs_out, out))
    if runs_out.exists() or out.exists():
        raise FileExistsError("Use fresh primary-run and report directories")
    manifest = dict(primary_evaluation_owner="TV4", training_owner="TV3",
                    primary_evaluation_source=str(source), training_reference=str(reference), runs={})
    comparisons = []
    for model in pilot_report.PILOTS:
        name = f"{model}_seed42"
        user, original = source / name, reference / name
        report = json.loads((user / "eval_val.json").read_text())
        baseline = json.loads((original / "eval_val.json").read_text())
        if report["metadata"]["checkpoint_sha256"] != baseline["metadata"]["checkpoint_sha256"]:
            raise ValueError(f"{name}: training reference belongs to another checkpoint")
        missing, checks = pilot_report._audit(source, model, 42, report)
        absent_evaluation = [item for item in missing if Path(item).name in EVALUATION_FILES]
        if absent_evaluation:
            raise ValueError(f"{name}: missing evaluation artifacts {absent_evaluation}")
        files = {file: user / file for file in EVALUATION_FILES}
        files.update({file: original / file for file in TRAINING_FILES})
        if any(not path.is_file() for path in files.values()):
            raise ValueError(f"{name}: missing original training records")
        for file in TRAINING_FILES:
            recorded = (baseline["metadata"].get(file) or {}).get("sha256")
            if recorded and file_sha256(original / file) != recorded:
                raise ValueError(f"{name}: reference {file} changed")
        left = predictions(source, "val", (model, 42), report)
        right = predictions(reference, "val", (model, 42), baseline)
        aligned(left, right)
        comparisons.append(dict(model_id=model, clean_delta_pp=100 * (report["summary"]["clean_accuracy"] - baseline["summary"]["clean_accuracy"]),
                                seen_delta_pp=100 * (report["summary"]["seen_accuracy"] - baseline["summary"]["seen_accuracy"]),
                                different_predictions=int((left["predictions"] != right["predictions"]).sum()),
                                total_predictions=int(left["predictions"].size)))
        manifest["runs"][name] = dict(**checks, files={file: {"origin": str(path), "sha256": file_sha256(path),
                                    "owner": "TV3" if file in TRAINING_FILES or file == "best.pt" else "TV4"} for file, path in files.items()})
    # Preflight every model before creating either destination. Evaluation bytes are never rewritten.
    for name, record in manifest["runs"].items():
        dest = runs_out / name
        dest.mkdir(parents=True)
        for file, item in record["files"].items():
            shutil.copyfile(item["origin"], dest / file)
    status = pilot_report.generate(runs_out, out)
    if status["status"] != "ready":
        raise ValueError("Primary bundle did not pass the handoff audit")
    (runs_out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_csv(out / "tables/tv3_reference_comparison.csv", comparisons)
    suite = (REPO / "configs/corruptions/eval_suite.yaml").read_bytes().replace(b"\r\n", b"\n")
    expected = report["metadata"]["suite"]["sha256"]
    candidates = (suite, suite.replace(b"\n", b"\r\n"))
    suite = next(value for value in candidates if hashlib.sha256(value).hexdigest() == expected)
    suite_path = out / "eval_suite.yaml"
    suite_path.write_bytes(suite)
    make_figures.generate(runs_out, "val", out / "analysis", model="P", baseline="B2",
                          data_root=data_root, suite_path=suite_path)
    (out / "README.md").write_text(
        "# TV4 phase 3: independent CPU validation\n\n"
        "Primary measurements are TV4's own B0/B1/B2/P seed-42 checkpoint evaluations. "
        "TV3 supplied trained models and their original training records. "
        "Those roles and exact source hashes are retained in source_manifest.json.\n\n"
        "Start with pilot_report.md, tables/pilot_comparison.csv and analysis/errors.pdf. "
        "TV3 results are reference-only in tables/tv3_reference_comparison.csv. "
        "No original evaluation JSON or predictions were overwritten or relabelled.\n\n"
        "These are single-seed clean/seen validation results, not final test results.\n", encoding="utf-8")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--training-root", type=Path, default=Path("runs"))
    parser.add_argument("--runs-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    args = parser.parse_args()
    status = prepare(args.evaluation_root, args.training_root, args.runs_out, args.out, args.data_root)
    print(f"{args.out}: {status['status']}; primary evaluation owner: TV4")


if __name__ == "__main__":
    main()
