"""Phase-2 plots must work from saved evaluation counts, without retraining."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from rgmfa.engine import evaluator as E

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def evaluated_run(tmp_path):
    suite = E.load_suite(ROOT / "configs/corruptions/eval_suite.yaml")
    rows = []
    predictions = {-1: [0, 0, 0, 1], 0: [0, 0, 1, 1], 1: [0, 1, 0, 1], 2: [1, 1, 0, 0]}
    conditions = [("clean", -1)] + [(family, level) for family, spec in suite["families"].items()
                                    if spec["group"] == "seen" for level in range(3)]
    for family, level in conditions:
        for i, target in enumerate([0, 0, 1, 1]):
            rows.append(dict(image_id=f"image_{i}", y_true=target, y_pred=predictions[level][i],
                             condition=family, level_idx=level))
    report = E.evaluate_predictions(rows, suite, ["alpha", "beta"])
    run = tmp_path / "B0_seed42"
    E.write_reports(report, rows, run, "val", {"run_id": run.name, "split": "val",
                    "data_kind": "synthetic_smoke", "checkpoint_inference": False})
    # TV3 already committed JSON counts, while weights and NPZ are kept separately.
    (run / "predictions_val.npz").unlink()
    return run


def test_cli_exports_existing_real_b0_without_weights_or_predictions(tmp_path):
    """The committed B0 report is re-scored whenever the suite version changes (docs/tv2-phase2.md), so the
    expected values come from the report itself, not from one suite version."""
    out = tmp_path / "b0"
    source = ROOT / "runs/B0_seed42/eval_val.json"
    before = source.read_bytes()
    report = json.loads(before)
    result = subprocess.run([sys.executable, "scripts/plots.py", "--run", "runs/B0_seed42",
                             "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with (out / "tables/conditions.csv").open(newline="", encoding="utf-8") as stream:
        rows = {(r["condition"], int(r["level_idx"])): r for r in csv.DictReader(stream)}
    assert len(rows) == len(report["conditions"]) == 10
    for cell in report["conditions"]:
        row = rows[cell["condition"], cell["level_idx"]]
        assert float(row["accuracy_pct"]) == pytest.approx(100 * cell["accuracy"])
        assert float(row["macro_f1_pct"]) == pytest.approx(100 * cell["macro_f1"])
    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["suite_version"] == report["suite_version"]
    assert provenance["source_report_sha256"] == E.file_sha256(source)
    assert provenance["metadata"]["checkpoint_inference"]
    assert source.read_bytes() == before


def test_counts_metrics_and_severity_exports_have_known_values(evaluated_run, tmp_path):
    from scripts import plots

    out = tmp_path / "report"
    plots.generate(evaluated_run, out)
    counts = np.loadtxt(out / "tables/confusion_clean.csv", delimiter=",", skiprows=1, usecols=(1, 2))
    assert counts.tolist() == [[2, 0], [1, 1]]  # rows=true, columns=predicted
    seen = np.loadtxt(out / "tables/confusion_seen.csv", delimiter=",", skiprows=1, usecols=(1, 2))
    assert seen.tolist() == [[9, 9], [9, 9]]  # nine equally sized corruption conditions
    with (out / "tables/severity.csv").open(newline="", encoding="utf-8") as stream:
        severity = list(csv.DictReader(stream))
    assert [int(row["severity"]) for row in severity] == [1, 2, 3]
    assert [float(row["mean_accuracy_pct"]) for row in severity] == [100, 50, 0]
    assert [int(row["n_conditions"]) for row in severity] == [3, 3, 3]
    with (out / "tables/per_class.csv").open(newline="", encoding="utf-8") as stream:
        classes = list(csv.DictReader(stream))
    assert len(classes) == 20
    assert float(classes[0]["f1_pct"]) == pytest.approx(80)
    for name in ("severity", "confusion_clean", "confusion_seen"):
        assert (out / f"figures/{name}.pdf").read_bytes().startswith(b"%PDF")
        with Image.open(out / f"figures/{name}.png") as image:
            assert image.width > 300 and image.height > 300
            assert np.asarray(image).std() > 5
    assert len(list((out / "tables").glob("confusion_*.csv"))) == 11


def test_existing_output_is_preserved(evaluated_run, tmp_path):
    from scripts import plots

    out = tmp_path / "report"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(FileExistsError):
        plots.generate(evaluated_run, out)
    assert list(out.iterdir()) == [marker]
    assert marker.read_text() == "keep"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows inherited permissions")
def test_export_inherits_parent_permissions_for_other_windows_accounts(evaluated_run, tmp_path):
    from scripts import plots

    shared = tmp_path / "shared"
    shared.mkdir()
    grant = subprocess.run(["icacls", str(shared), "/grant", "*S-1-5-32-545:(OI)(CI)RX"],
                           capture_output=True, text=True)
    assert grant.returncode == 0, grant.stderr
    out = shared / "report"
    plots.generate(evaluated_run, out)
    quoted = str(out).replace("'", "''")
    result = subprocess.run(["powershell", "-NoProfile", "-Command",
                             f"$rules = (Get-Acl -LiteralPath '{quoted}').GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]); "
                             "[bool]($rules | Where-Object { $_.IdentityReference.Value -eq 'S-1-5-32-545' })"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True", "Export must inherit its destination's read permissions"


@pytest.mark.parametrize("mutation", ["partial", "unseen", "count", "path"])
def test_invalid_or_out_of_phase_reports_fail_before_export(evaluated_run, tmp_path, mutation):
    from scripts import plots

    source = evaluated_run / "eval_val.json"
    report = json.loads(source.read_text())
    if mutation == "partial":
        report["suite_complete"] = False
    elif mutation == "unseen":
        report["conditions"][1]["group"] = "unseen"
    elif mutation == "count":
        report["conditions"][0]["confusion_matrix"][0][0] = 99
    else:
        report["conditions"][1]["condition"] = "../escape"
    source.write_text(json.dumps(report))
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        plots.generate(evaluated_run, out)
    assert not out.exists()
