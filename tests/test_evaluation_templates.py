import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_template_command_creates_empty_measurements_and_lncs_tables(tmp_path):
    result = subprocess.run([sys.executable, "scripts/aggregate_results.py", "--init-templates",
                             "--output-root", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with (tmp_path / "results/tables/templates/main_results.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["model_id"] for r in rows} == {"B0", "B1", "B2", "A0", "A1", "A1c", "A2", "P", "X"}
    assert all(r["unseen_accuracy_mean_pct"] == "" and r["n_seeds"] == "" for r in rows)
    assert (tmp_path / "paper/tables/main.tex").is_file()
    # Re-running must not erase a table that a later experiment has already filled.
    marker = tmp_path / "paper/tables/main.tex"
    marker.write_text("keep measured table", encoding="utf-8")
    result = subprocess.run([sys.executable, "scripts/aggregate_results.py", "--init-templates",
                             "--output-root", str(tmp_path)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert marker.read_text(encoding="utf-8") == "keep measured table"
