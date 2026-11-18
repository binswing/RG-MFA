"""Analytic fixtures for the checkpoint, reporting and paired-analysis interfaces."""
import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch

from rgmfa.engine import evaluator as E
from rgmfa.models import build_model
from scripts import aggregate_results, benchmark_efficiency, make_figures, stats


def test_checkpoint_to_validation_and_cpu_timing(tmp_path):
    splits = tmp_path / "splits"
    splits.mkdir()
    classes = sorted(f"c{i}" for i in range(45))
    (splits / "classes.txt").write_text("\n".join(classes))
    (splits / "val.txt").write_text("c0/one.jpg\n")
    (tmp_path / "c0").mkdir()
    Image.new("RGB", (32, 32)).save(tmp_path / "c0/one.jpg")
    run = tmp_path / "B0_seed42"
    run.mkdir()
    config = {"name": "B0", "model": {"fusion": "layer4"}, "data": {
        "root": str(tmp_path), "splits_dir": str(splits), "image_size": 32, "num_workers": 0}}
    model = build_model({"weights": None})
    torch.save({"config": config, "state_dict": model.state_dict()}, run / "best.pt")
    E.evaluate(run, data_kind="synthetic_smoke", device="cpu")
    report = json.loads((run / "eval_val.json").read_text())
    assert report["metadata"]["checkpoint_inference"]
    assert report["paired_predictions_sha256"] == E.file_sha256(run / "predictions_val.npz")
    assert len(report["conditions"]) == 10
    assert report["summary"]["unseen_accuracy"] is None
    assert report["conditions"][0]["n_samples"] == 1
    timing = benchmark_efficiency.measure(run, device="cpu", batch_sizes=[1], warmup=0, iterations=1, repeats=1)
    assert timing[0]["latency_ms_per_image"] > 0
    assert timing[0]["total_params"] == sum(p.numel() for p in model.parameters())
    with pytest.raises(ValueError, match="real|eligible"):
        aggregate_results.aggregate(tmp_path, "val", tmp_path / "out")


def make_reports(tmp_path, split="val"):
    suite = E.load_suite(E.REPO / "configs/corruptions/eval_suite.yaml")
    for model, preds in [("B2", [0, 0]), ("P", [0, 1])]:
        for seed in (42, 123):
            run = tmp_path / f"{model}_seed{seed}"
            groups = [("clean", -1)] + [(f, i) for f,s in suite["families"].items()
                                        if split == "test" or s["group"] == "seen" for i in range(3)]
            rows = [dict(image_id=f"c{y}/one.jpg", y_true=y, y_pred=preds[y], condition=f, level_idx=i)
                    for f,i in groups for y in range(2)]
            if model == "P":
                for row in rows:
                    row["gates"] = [.2, .3, .5]
            report = E.evaluate_predictions(rows, suite, ["c0", "c1"], include_unseen=split == "test")
            report["suite_fingerprint"] = "fixture"
            metadata = {"data_kind": "real", "split": split, "run_id": run.name, "design_frozen": split == "test",
                        "image_coverage_checked": True, "split_list_canonical": True,
                        **{k: {"sha256": k} for k in ["classes", "suite", "split_list"]}}
            E.write_reports(report, rows, run, split, metadata)


def test_calibration_figure_uses_committed_measurements_without_checkpoints(tmp_path):
    path = tmp_path / "calibration.pdf"
    make_figures.calibration_figure(path)
    assert path.read_bytes().startswith(b"%PDF")


def test_held_out_report_preserves_uncertainty_in_paper(tmp_path):
    make_reports(tmp_path, "test")
    out = tmp_path / "final"
    aggregate_results.aggregate(tmp_path, "test", out)
    comparison = json.loads((out / "tables/P_vs_B2.json").read_text())
    assert comparison["endpoint"] == "unseen"
    assert comparison["delta_pp"] == 50
    assert not comparison["primary_hypothesis_supported"]
    assert comparison["clean_guardrail_met"]
    headline = (out / "paper/tables/headline.tex").read_text()
    assert "50.00" in headline and "interval" in headline


def test_measured_report_statistics_and_figures(tmp_path):
    make_reports(tmp_path)
    out = tmp_path / "out"
    aggregate_results.aggregate(tmp_path, "val", out)
    with (out / "tables/main_results.csv").open() as stream:
        rows = {r["model_id"]: r for r in csv.DictReader(stream)}
    assert float(rows["B2"]["clean_accuracy_mean_pct"]) == 50
    assert float(rows["P"]["clean_accuracy_sd_pct"]) == 0
    assert rows["P"]["unseen_accuracy_mean_pct"] == ""
    assert (out / "paper/tables/main.tex").is_file()
    assert "validation" in (out / "paper/tables/headline.tex").read_text().lower()
    comparison = stats.compare(tmp_path, "val", "P", "B2", 201, 12)
    assert comparison["delta_pp"] == 50
    assert comparison["ci95_pp"] == [0, 100]
    assert comparison["n_images"] == 2 and comparison["seeds"] == [42, 123]
    assert comparison["endpoint"] == "seen"
    for name in ("c0", "c1"):
        (tmp_path / name).mkdir()
        Image.new("RGB", (32, 32)).save(tmp_path / name / "one.jpg")
    # Use the actual suite digest to reproduce the corruptions for the image grid.
    suite_path = E.REPO / "configs/corruptions/eval_suite.yaml"
    for path in tmp_path.glob("*/eval_val.json"):
        payload = json.loads(path.read_text())
        payload["metadata"]["suite"]["sha256"] = E.file_sha256(suite_path)
        path.write_text(json.dumps(payload))
    make_figures.generate(tmp_path, "val", out / "paper/figures", "P", "B2", data_root=tmp_path)
    with (out / "paper/figures/gate_distribution.csv").open() as stream:
        gate = next(csv.DictReader(stream))
    assert float(gate["mean"]) == pytest.approx(.2)
    assert float(gate["sd"]) == pytest.approx(0)
    for name in ("severity", "families", "confusion", "gates", "errors"):
        assert (out / f"paper/figures/{name}.pdf").stat().st_size > 1000
    path = tmp_path / "P_seed42/predictions_val.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    arrays["predictions"][0, 0] = 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="align|IDs|digest"):
        stats.compare(tmp_path, "val", "P", "B2", 201, 12)
