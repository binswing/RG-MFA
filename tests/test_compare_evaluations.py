"""scripts/compare_evaluations.py: two evaluations of one checkpoint, compared by accuracy and by paired predictions."""
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from rgmfa.engine import evaluator as E
from scripts import compare_evaluations

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs/corruptions/eval_suite.yaml"
TRUTH = [0, 0, 1, 1]


def make_run(root, model="B2", seed=42, flips=0, weights=b"fixture weights"):
    """A real-looking evaluation of 4 images; the first `flips` predictions of every condition are wrong."""
    suite = E.load_suite(SUITE)
    names = (ROOT / "data/splits/classes.txt").read_text(encoding="utf-8").splitlines()
    cells = [("clean", -1)] + [(family, level) for family, spec in suite["families"].items()
                               if spec["group"] == "seen" for level in range(3)]
    rows = [dict(image_id=f"image_{i}", y_true=truth, y_pred=1 - truth if i < flips else truth,
                 condition=family, level_idx=level)
            for family, level in cells for i, truth in enumerate(TRUTH)]
    report = E.evaluate_predictions(rows, suite, names)
    run = root / f"{model}_seed{seed}"
    metadata = dict(data_kind="real", split="val", run_id=run.name, model_id=model, training_seed=seed,
                    checkpoint_inference=True, checkpoint_sha256=hashlib.sha256(weights).hexdigest(),
                    image_coverage_checked=True, split_list_canonical=True, image_size=224,
                    **{key: {"sha256": E.text_sha256(ROOT / path)} for key, path in {
                        "suite": SUITE, "classes": "data/splits/classes.txt",
                        "split_list": "data/splits/val.txt"}.items()})
    E.write_reports(report, rows, run, "val", metadata)
    return run


def test_counts_the_predictions_that_differ(tmp_path):
    make_run(tmp_path / "reference")
    make_run(tmp_path / "reference", "P")
    make_run(tmp_path / "again", flips=1)
    [row] = compare_evaluations.compare(tmp_path / "again", tmp_path / "reference")
    assert row["run_id"] == "B2_seed42"
    assert row["clean_delta_pp"] == pytest.approx(-25) and row["seen_delta_pp"] == pytest.approx(-25)
    assert (row["different_predictions"], row["total_predictions"]) == (10, 40)     # 1 image in each of 10 conditions


def test_without_both_prediction_files_only_accuracy_is_compared(tmp_path):
    make_run(tmp_path / "reference")
    (make_run(tmp_path / "again") / "predictions_val.npz").unlink()
    [row] = compare_evaluations.compare(tmp_path / "again", tmp_path / "reference")
    assert row["clean_delta_pp"] == 0 and row["different_predictions"] is None and row["total_predictions"] is None


@pytest.mark.parametrize("problem", ["checkpoint", "missing", "suite"])
def test_refuses_evaluations_that_are_not_comparable(tmp_path, problem):
    make_run(tmp_path / "reference", "P" if problem == "missing" else "B2",
             weights=b"other weights" if problem == "checkpoint" else b"fixture weights")
    run = make_run(tmp_path / "again")
    if problem == "suite":
        report = (run / "eval_val.json").read_text(encoding="utf-8")
        (run / "eval_val.json").write_text(report.replace(E.text_sha256(SUITE), "0" * 64), encoding="utf-8")
    with pytest.raises(ValueError, match={"checkpoint": "same hashed checkpoint", "missing": "no val evaluation",
                                          "suite": "suite"}[problem]):
        compare_evaluations.compare(tmp_path / "again", tmp_path / "reference")


def test_cli_writes_the_csv_once(tmp_path):
    make_run(tmp_path / "reference")
    make_run(tmp_path / "again", flips=2)
    out = tmp_path / "comparison.csv"
    command = [sys.executable, "scripts/compare_evaluations.py", "--runs-dir", str(tmp_path / "again"),
               "--reference", str(tmp_path / "reference"), "--out", str(out)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "B2_seed42: clean -50.0000 pp, seen -50.0000 pp, 20 of 40 predictions differ" in result.stdout
    with out.open(newline="", encoding="utf-8") as stream:
        assert next(csv.DictReader(stream))["different_predictions"] == "20"
    again = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert again.returncode != 0 and out.stat().st_size > 0                      # an existing CSV is never replaced


def test_committed_cpu_check_matches_the_committed_evaluations():
    """results/tv4_phase3/cpu_check: TV4's CPU evaluation of four seed-42 checkpoints against TV3's
    (docs/tv4-phase3.md). The accuracy differences follow from the committed evaluation files; the prediction counts
    need the CPU npz files."""
    with (ROOT / "results/tv4_phase3/cpu_check/tv3_reference_comparison.csv").open(newline="", encoding="utf-8") as f:
        committed = {f"{row['model_id']}_seed42": row for row in csv.DictReader(f)}
    rows = compare_evaluations.compare(ROOT / "runs/tv4_phase3_cpu", ROOT / "runs")
    assert [row["run_id"] for row in rows] == sorted(committed)
    for row in rows:
        assert row["clean_delta_pp"] == pytest.approx(float(committed[row["run_id"]]["clean_delta_pp"]), abs=1e-9)
        assert row["seen_delta_pp"] == pytest.approx(float(committed[row["run_id"]]["seen_delta_pp"]), abs=1e-9)
