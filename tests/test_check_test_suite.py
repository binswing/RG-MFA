"""scripts/check_test_suite.py: the parts that need no images."""
import json
from pathlib import Path

import pytest

from scripts import check_test_suite

ROOT = Path(__file__).resolve().parents[1]


def test_only_the_fingerprint_line_changed_since_the_validation_runs(tmp_path):
    recorded = json.loads((ROOT / "runs/P_seed42/eval_val.json").read_text(encoding="utf-8"))["metadata"]["suite"]["sha256"]
    suite = ROOT / check_test_suite.SUITE
    assert check_test_suite.suite_without_fingerprint(suite) == recorded
    changed = tmp_path / "suite.yaml"
    changed.write_text(suite.read_text(encoding="utf-8").replace("0.26", "0.27"), encoding="utf-8")
    assert check_test_suite.suite_without_fingerprint(changed) != recorded
    changed.write_text("fingerprint: null\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one fingerprint line"):
        check_test_suite.suite_without_fingerprint(changed)


def test_b0_losses_are_measured_from_each_seeds_own_clean_accuracy():
    def run(clean, noise):
        return {"conditions": [{"condition": "clean", "level_idx": -1, "accuracy": clean},
                               {"condition": "gaussian_noise", "level_idx": 1, "accuracy": noise}]}
    [row] = check_test_suite.b0_losses({"B0_seed1": run(.96, .76), "B0_seed2": run(.94, .70), "P_seed1": run(.9, .1)}
                                       ).to_dict("records")
    assert (row["family"], row["level"], row["target_pp"]) == ("gaussian_noise", "L2", 20)
    assert (row["loss_mean_pp"], row["loss_min_pp"], row["loss_max_pp"]) == pytest.approx((22, 20, 24))


def test_the_report_in_the_repo_has_no_failed_check():
    report = (ROOT / "results/tables/test_suite_check.md").read_text(encoding="utf-8")
    assert " 0 FAIL" in report and "No model was loaded" in report
