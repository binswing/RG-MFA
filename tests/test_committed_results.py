"""The committed test results: the run index, the reports and the prediction files belong together."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_index_matches_the_committed_test_reports():
    with (REPO / "experiments/index.csv").open(newline="", encoding="utf-8") as stream:
        rows = {r["run_id"]: r for r in csv.DictReader(stream) if r["status"] == "test_done"}
    assert set(rows) == {p.parent.name for p in REPO.glob("runs/*/eval_test.json")}
    assert len(rows) == 21
    for run_id, row in rows.items():
        folder = REPO / "runs" / run_id
        report = json.loads((folder / "eval_test.json").read_text(encoding="utf-8"))
        assert row["eval_test_json"] == f"runs/{run_id}/eval_test.json"
        for score in ("clean_accuracy", "seen_accuracy", "unseen_accuracy"):
            assert float(row[f"test_{score}"]) == pytest.approx(report["summary"][score], abs=1e-6), (run_id, score)
        digest = hashlib.sha256((folder / "predictions_test.npz").read_bytes()).hexdigest()
        assert digest == report["paired_predictions_sha256"], run_id
