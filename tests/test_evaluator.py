"""TV4 contract tests; synthetic fixtures never stand in for model results."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from rgmfa.engine import evaluator as E


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs/corruptions/eval_suite.yaml"
CLASSES = [f"class_{i}" for i in range(45)]


def rows_for(suite, include_unseen=False):
    rows = []
    conditions = [("clean", -1)] + [
        (family, index) for family, spec in suite["families"].items()
        if include_unseen or spec["group"] == "seen"
        for index in range(len(spec["levels"]))
    ]
    for condition, level in conditions:
        for i in range(2):
            rows.append(dict(image_id=f"class_{i}/image.jpg", y_true=i, y_pred=i,
                             condition=condition, level_idx=level))
    return rows


def test_selection_suite_holds_out_unseen_and_keeps_overall_undefined():
    suite = E.load_suite(SUITE)
    report = E.evaluate_predictions(rows_for(suite), suite, CLASSES)
    assert report["suite_complete"]
    assert not report["full_suite_complete"]
    assert len(report["conditions"]) == 10
    assert report["summary"]["selection_score"] == 1
    assert report["summary"]["unseen_accuracy"] is None
    assert report["summary"]["mean_corrupted_accuracy"] is None


def test_selection_weights_clean_and_seen_mean_equally():
    suite = E.load_suite(SUITE)
    rows = rows_for(suite)
    for row in rows:
        if row["condition"] != "clean":
            row["y_pred"] = 0
    report = E.evaluate_predictions(rows, suite, CLASSES)
    assert report["summary"]["seen_accuracy"] == .5
    assert report["summary"]["selection_score"] == .75


def test_full_suite_uses_all_fifteen_cells_and_fixed_class_universe():
    suite = E.load_suite(SUITE)
    report = E.evaluate_predictions(rows_for(suite, True), suite, CLASSES, include_unseen=True)
    assert report["full_suite_complete"]
    assert len(report["conditions"]) == 16
    assert report["summary"]["mean_corrupted_accuracy"] == 1
    assert report["summary"]["clean_macro_f1"] == pytest.approx(2 / 45)


@pytest.mark.parametrize("mutation", ["duplicate", "id", "label", "condition", "level", "prediction"])
def test_invalid_paired_predictions_are_rejected(mutation):
    suite = E.load_suite(SUITE)
    rows = rows_for(suite)
    if mutation == "duplicate":
        rows.append(dict(rows[0]))
    else:
        updates = {"id": {"image_id": "other"}, "label": {"y_true": 1},
                   "condition": {"condition": "typo"}, "level": {"level_idx": 3},
                   "prediction": {"y_pred": 45}}
        rows[2].update(updates[mutation])
    with pytest.raises(ValueError):
        E.evaluate_predictions(rows, suite, CLASSES)


def test_partial_is_explicit_and_never_claims_full_suite():
    suite = E.load_suite(SUITE)
    with pytest.raises(ValueError):
        E.evaluate_predictions(rows_for(suite)[:4], suite, CLASSES)
    report = E.evaluate_predictions(rows_for(suite)[:4], suite, CLASSES, allow_partial=True)
    assert not report["suite_complete"]
    assert report["summary"]["selection_score"] is None
    assert report["missing_conditions"]


def test_pre_freeze_scope_does_not_accept_unseen_rows():
    suite = E.load_suite(SUITE)
    with pytest.raises(ValueError):
        E.evaluate_predictions(rows_for(suite, True), suite, CLASSES)


def test_manifest_validates_id_and_label_identity():
    suite = E.load_suite(SUITE)
    rows = rows_for(suite)
    E.evaluate_predictions(rows, suite, CLASSES,
                           manifest={f"class_{i}/image.jpg": i for i in range(2)})
    with pytest.raises(ValueError):
        E.evaluate_predictions(rows, suite, CLASSES, manifest={"wrong": 0})


def test_freeze_marker_excludes_commented_example_and_accepts_real_decision(tmp_path):
    decision = tmp_path / "decisions.md"
    decision.write_text("<!--\n| 2026-11-24 | DESIGN FREEZE: example | x | x |\n-->\n", encoding="utf-8")
    assert not E.design_frozen(decision)
    for kwargs in (dict(split="test"), dict(split="val", include_unseen=True)):
        with pytest.raises(ValueError, match="DESIGN FREEZE"):
            E.evaluate(tmp_path / "run", decisions_path=decision, **kwargs)
    decision.write_text("| 2026-11-24 | DESIGN FREEZE: reviewed v1 | run42 | TV1+TV4 |\n", encoding="utf-8")
    assert E.design_frozen(decision)
    assert E.design_frozen(ROOT / "docs/decisions.md")          # frozen on 2026-12-11


def test_torch_adapter_uses_eval_and_saves_gates_then_restores_mode():
    class Model(torch.nn.Module):
        def forward(self, image):
            assert not self.training and not torch.is_grad_enabled()
            return {"logits": image, "gates": torch.ones(len(image), 3) / 3}

    model = Model().train()
    loaders = {("clean", -1): [{"image": torch.tensor([[2., 0.], [0., 2.]]),
                                "label": torch.tensor([0, 1]), "image_id": ["a", "b"]}]}
    rows = E.evaluate_model(model, loaders, num_classes=2)
    assert model.training
    assert [r["y_pred"] for r in rows] == [0, 1]
    assert rows[0]["gates"] == pytest.approx([1/3] * 3)


def test_adapter_preserves_a_frozen_batchnorm_child_during_training():
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2)).train()
    model[0].eval()
    loaders = {("clean", -1): [{"image": torch.tensor([[2., 0.], [0., 2.]]),
                                "label": torch.tensor([0, 1]), "image_id": ["a", "b"]}]}
    E.evaluate_model(model, loaders, num_classes=2)
    assert model.training
    assert not model[0].training


@pytest.mark.parametrize("image", [torch.tensor([[float("nan"), 0.]]), torch.ones(1, 3)])
def test_bad_logits_raise_and_restore_training_mode(image):
    model = torch.nn.Identity().train()
    loaders = {("clean", -1): [{"image": image, "label": torch.tensor([0]), "image_id": ["a"]}]}
    with pytest.raises(ValueError):
        E.evaluate_model(model, loaders, num_classes=2)
    assert model.training


def test_reports_roundtrip_paired_npz_and_csv_units_without_overwrite(tmp_path):
    suite = E.load_suite(SUITE)
    rows = rows_for(suite)
    report = E.evaluate_predictions(rows, suite, CLASSES)
    E.write_reports(report, rows, tmp_path, "val", {"data_kind": "synthetic_smoke"})
    parsed = json.loads((tmp_path / "eval_val.json").read_text())
    assert parsed["summary"]["clean_accuracy"] == 1
    assert parsed["metadata"]["data_kind"] == "synthetic_smoke"
    with (tmp_path / "eval_val_conditions.csv").open(newline="", encoding="utf-8") as stream:
        assert float(next(csv.DictReader(stream))["accuracy_pct"]) == 100
    with np.load(tmp_path / "predictions_val.npz", allow_pickle=False) as saved:
        assert saved["predictions"].shape == (10, 2)
        assert saved["image_ids"].tolist() == ["class_0/image.jpg", "class_1/image.jpg"]
    with pytest.raises(FileExistsError):
        E.write_reports(report, rows, tmp_path, "val", {})


def test_csv_cli_smoke_is_runnable_from_repo_root_and_test_is_guarded(tmp_path):
    command = [sys.executable, "scripts/evaluate.py", "--run", str(tmp_path / "smoke"),
               "--predictions", "examples/tv4/predictions.csv", "--classes", "examples/tv4/classes.txt",
               "--allow-partial", "--data-kind", "synthetic_smoke"]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "smoke/eval_val.json").is_file()
    result = subprocess.run(command + ["--split", "test"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Final test requires real predictions and a complete suite" in result.stderr


def _real_val(tmp_path, monkeypatch, split_ids):
    """Real-data val evaluation of two perfect clean+seen predictions against a temporary split dir."""
    splits = tmp_path / "splits"
    splits.mkdir()
    if split_ids is not None:
        (splits / "val.txt").write_text("\n".join(split_ids) + "\n", encoding="utf-8")
    monkeypatch.setattr(E, "SPLITS_DIR", splits)
    predictions = tmp_path / "predictions.csv"
    with predictions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(E.FIELDS))
        writer.writeheader()
        writer.writerows(rows_for(E.load_suite(SUITE)))
    return lambda: E.evaluate(tmp_path / "run", "val", predictions_path=predictions,
                              classes_path=ROOT / "examples/tv4/classes.txt")


def test_real_val_without_split_list_is_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="split list"):
        _real_val(tmp_path, monkeypatch, None)()
    assert not (tmp_path / "run/eval_val.json").exists()


def test_real_val_with_unscored_images_is_refused(tmp_path, monkeypatch):
    evaluate = _real_val(tmp_path, monkeypatch, [f"class_{i}/image.jpg" for i in range(3)])  # 3 listed, 2 scored
    with pytest.raises(ValueError, match="split manifest"):
        evaluate()


def test_real_val_checks_default_split_list_and_writes_portable_paths(tmp_path, monkeypatch):
    report = _real_val(tmp_path, monkeypatch, [f"class_{i}/image.jpg" for i in range(2)])()
    assert report["summary"]["selection_score"] == 1
    meta = json.loads((tmp_path / "run/eval_val.json").read_text(encoding="utf-8"))["metadata"]
    assert meta["image_coverage_checked"] and meta["split_list_canonical"]
    assert meta["classes"]["path"] == "examples/tv4/classes.txt"
    assert meta["suite"]["path"] == "configs/corruptions/eval_suite.yaml"
    assert meta["predictions"]["path"].endswith("predictions.csv")
    paths = [entry["path"] for entry in meta.values() if isinstance(entry, dict) and "path" in entry]
    assert len(paths) == 4
    assert all(not Path(p).is_absolute() and ":" not in p and "\\" not in p for p in paths)
