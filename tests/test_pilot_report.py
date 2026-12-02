"""Analytic phase-3 checks: missing models stay missing, never scored as zero."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from rgmfa.engine import evaluator as E

ROOT = Path(__file__).resolve().parents[1]


def make_run(root, model="B0", perfect=False):
    suite = E.load_suite(ROOT / "configs/corruptions/eval_suite.yaml")
    names = (ROOT / "data/splits/classes.txt").read_text().splitlines()
    preds = {-1: [0, 0, 0, 1], 0: [0, 0, 1, 1], 1: [0, 1, 0, 1], 2: [1, 1, 0, 0]}
    cells = [("clean", -1)] + [(family, level) for family, spec in suite["families"].items()
                              if spec["group"] == "seen" for level in range(3)]
    rows = [dict(image_id=f"image_{i}", y_true=truth,
                 y_pred=truth if perfect else preds[level][i], condition=family, level_idx=level)
            for family, level in cells for i, truth in enumerate([0, 0, 1, 1])]
    report = E.evaluate_predictions(rows, suite, names)
    run = root / f"{model}_seed42"
    metadata = dict(data_kind="real", split="val", run_id=run.name, model_id=model, training_seed=42,
                    checkpoint_inference=True, checkpoint_sha256=hashlib.sha256(b"fixture weights").hexdigest(),
                    image_coverage_checked=True, split_list_canonical=True, image_size=224,
                    **{key: {"sha256": E.file_sha256(ROOT / path)} for key, path in {
                        "suite": "configs/corruptions/eval_suite.yaml", "classes": "data/splits/classes.txt",
                        "split_list": "data/splits/val.txt"}.items()})
    E.write_reports(report, rows, run, "val", metadata)
    return run


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_cli_builds_available_b0_and_explicit_handoff_gaps(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs)
    out = tmp_path / "pilot"
    result = subprocess.run([sys.executable, "scripts/pilot_report.py", "--runs-dir", str(runs),
                             "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    rows = {r["model_id"]: r for r in read_csv(out / "tables/pilot_comparison.csv")}
    assert float(rows["B0"]["clean_accuracy_pct"]) == 75
    assert float(rows["B0"]["corrupted_seen_accuracy_pct"]) == 50
    assert float(rows["B0"]["corrupted_seen_macro_f1_pct"]) == pytest.approx(100 / 45)
    assert rows["B1"]["status"] == "pending_evaluation" and rows["B1"]["clean_accuracy_pct"] == ""
    status = json.loads((out / "status.json").read_text())
    assert status["status"] == "waiting_for_handoff"
    assert status["missing_models"] == ["B1", "B2", "P"]
    assert "B0_seed42/best.pt" in status["missing_artifacts"]
    assert "B1" in (out / "handoff_needed.md").read_text()
    assert (out / "figures/pilot_accuracy.png").is_file()


def test_common_confusions_and_class_degradation_use_counts(tmp_path):
    from scripts import pilot_report

    runs = tmp_path / "runs"
    make_run(runs)
    out = tmp_path / "pilot"
    pilot_report.generate(runs, out)
    pairs = read_csv(out / "tables/common_confusions.csv")
    clean = next(row for row in pairs if row["group"] == "clean")
    seen = next(row for row in pairs if row["group"] == "seen")
    assert (int(clean["true_class_id"]), int(clean["predicted_class_id"]), int(clean["error_count"])) == (1, 0, 1)
    assert float(clean["true_class_rate_pct"]) == 50
    assert (int(seen["true_class_id"]), int(seen["predicted_class_id"]), int(seen["error_count"])) == (0, 1, 9)
    assert float(seen["fraction_of_errors_pct"]) == 50
    classes = read_csv(out / "tables/class_degradation.csv")
    alpha = next(row for row in classes if row["class_id"] == "0")
    assert float(alpha["f1_drop_pp"]) == pytest.approx(30)
    assert float(alpha["mean_seen_recall_pct"]) == 50


def test_second_model_is_compared_on_same_seed_and_suite(tmp_path):
    from scripts import pilot_report

    runs = tmp_path / "runs"
    make_run(runs)
    make_run(runs, "B1", perfect=True)
    out = tmp_path / "pilot"
    pilot_report.generate(runs, out)
    rows = {r["model_id"]: r for r in read_csv(out / "tables/pilot_comparison.csv")}
    assert float(rows["B1"]["corrupted_seen_accuracy_pct"]) == 100
    assert float(rows["B1"]["seen_accuracy_delta_vs_b0_pp"]) == 50
    assert json.loads((out / "status.json").read_text())["missing_models"] == ["B2", "P"]


@pytest.mark.parametrize("mutation", ["suite", "checkpoint", "corrupt_weights", "count",
                                      "summary", "macro_f1", "class_f1", "class_recall"])
def test_incompatible_or_unverified_inputs_are_rejected(tmp_path, mutation):
    from scripts import pilot_report

    runs = tmp_path / "runs"
    run = make_run(runs)
    path = run / "eval_val.json"
    report = json.loads(path.read_text())
    if mutation == "suite":
        report["metadata"]["suite"]["sha256"] = "old-suite"
    elif mutation == "checkpoint":
        report["metadata"]["checkpoint_inference"] = False
    elif mutation == "corrupt_weights":
        (run / "best.pt").write_bytes(b"changed")
    elif mutation == "summary":
        report["summary"]["seen_accuracy"] = 1.0
    elif mutation == "macro_f1":
        report["conditions"][1]["macro_f1"] = 1.0
    elif mutation == "class_f1":
        report["conditions"][0]["per_class"][0]["f1"] = 1.0
    elif mutation == "class_recall":
        report["conditions"][0]["per_class"][1]["recall"] = 1.0
    else:
        report["conditions"][0]["confusion_matrix"][0][0] += 3
    path.write_text(json.dumps(report))
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        pilot_report.generate(runs, out)
    assert not out.exists()


def test_existing_output_is_not_replaced(tmp_path):
    from scripts import pilot_report

    out = tmp_path / "pilot"
    out.mkdir()
    marker = out / "keep"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        pilot_report.generate(tmp_path / "runs", out)
    assert marker.read_text() == "keep"


def test_linux_suite_line_endings_are_accepted_without_changing_source(tmp_path):
    from scripts import pilot_report

    runs = tmp_path / "runs"
    run = make_run(runs)
    path = run / "eval_val.json"
    report = json.loads(path.read_text())
    suite = (ROOT / "configs/corruptions/eval_suite.yaml").read_bytes().replace(b"\r\n", b"\n")
    report["metadata"]["suite"]["sha256"] = hashlib.sha256(suite).hexdigest()
    path.write_text(json.dumps(report))
    status = pilot_report.generate(runs, tmp_path / "pilot")
    assert status["available_models"] == ["B0"]


def test_handoff_preserves_user_evaluation_as_primary_and_training_attribution(tmp_path):
    from scripts import tv4_handoff

    source, training = tmp_path / "user", tmp_path / "training"
    for model in ("B0", "B1", "B2", "P"):
        run = make_run(source, model)
        (run / "best.pt").write_bytes(b"fixture weights")
        original = make_run(training, model)
        (original / "config.yaml").write_text("data: {train_fraction: 1.0}\n")
        (original / "meta.json").write_text(json.dumps({"epochs_done": 25, "eval_suite": {"version": 2}}))
        (original / "log.csv").write_text("epoch\n0\n")
    before = (source / "P_seed42/eval_val.json").read_bytes()
    out = tmp_path / "handoff"
    tv4_handoff.prepare(source, training, tmp_path / "primary", out)
    assert (tmp_path / "primary/P_seed42/eval_val.json").read_bytes() == before
    manifest = json.loads((out / "source_manifest.json").read_text())
    assert manifest["primary_evaluation_owner"] == "TV4"
    assert manifest["training_owner"] == "TV3"
    assert manifest["runs"]["P_seed42"]["files"]["best.pt"]["owner"] == "TV3"
    assert json.loads((out / "status.json").read_text())["status"] == "ready"
    assert (out / "analysis/error_examples.csv").is_file()


def test_handoff_rejects_training_records_for_another_checkpoint(tmp_path):
    from scripts import tv4_handoff

    source, training = tmp_path / "user", tmp_path / "training"
    for model in ("B0", "B1", "B2", "P"):
        run = make_run(source, model)
        (run / "best.pt").write_bytes(b"fixture weights")
        original = make_run(training, model)
        report = json.loads((original / "eval_val.json").read_text())
        report["metadata"]["checkpoint_sha256"] = "different-checkpoint"
        (original / "eval_val.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="checkpoint"):
        tv4_handoff.prepare(source, training, tmp_path / "primary", tmp_path / "out")
    assert not (tmp_path / "primary").exists()
