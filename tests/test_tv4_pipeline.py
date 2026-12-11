"""Analytic fixtures for the checkpoint, reporting and paired-analysis interfaces."""
import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch

from rgmfa.engine import evaluator as E
from rgmfa.models import build_model
from scripts import aggregate_results, benchmark_efficiency, make_figures, plots, stats


def test_checkpoint_to_validation_and_cpu_timing(tmp_path, skip_fingerprint_check):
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
    (run / "predictions_val.csv").write_text("stale,export\n")   # a left-over CSV is never used implicitly
    E.evaluate(run, data_kind="synthetic_smoke", device="cpu")
    report = json.loads((run / "eval_val.json").read_text())
    assert report["metadata"]["checkpoint_inference"]
    assert report["metadata"]["checkpoint_sha256"] == E.file_sha256(run / "best.pt")
    assert report["paired_predictions_sha256"] == E.file_sha256(run / "predictions_val.npz")
    assert len(report["conditions"]) == 10
    assert report["summary"]["unseen_accuracy"] is None
    assert report["conditions"][0]["n_samples"] == 1
    phase2 = plots.generate(run, tmp_path / "phase2")
    assert (phase2 / "tables/severity.csv").is_file()
    assert (phase2 / "figures/confusion_clean.png").is_file()
    assert json.loads((phase2 / "provenance.json").read_text())["metadata"]["checkpoint_sha256"] == E.file_sha256(run / "best.pt")
    timing = benchmark_efficiency.measure([run], device="cpu", batch_sizes=[1], warmup=0, iterations=1, repeats=1)
    assert timing[0]["latency_ms_per_image"] > 0
    assert timing[0]["total_params"] == sum(p.numel() for p in model.parameters())
    with pytest.raises(ValueError, match="real|eligible"):
        aggregate_results.aggregate(tmp_path, "val", tmp_path / "out")


def test_benchmark_alternates_the_models_in_every_repeat(tmp_path, monkeypatch):
    """Timing one model after the other gave 20, 52 and 33 ms for B0, B1 and B2, which are the same network."""
    class Model:
        def __init__(self, name): self.name = name
        def to(self, device): return self
        def parameters(self): return iter(())
    order = []
    monkeypatch.setattr(benchmark_efficiency, "load_checkpoint",
                        lambda path, device: (Model(path.parent.name), {"name": path.parent.name}))
    monkeypatch.setattr(benchmark_efficiency, "file_sha256", lambda path: "fixture")
    monkeypatch.setattr(benchmark_efficiency, "_forward",
                        lambda model, image, passes, precision: order.append(model.name) or len(order))
    rows = benchmark_efficiency.measure([tmp_path / name for name in ("A", "B", "C")], "cpu", [1, 2],
                                        warmup=0, iterations=1, repeats=3)
    assert "".join(order[:9]) == "ABCBCACAB" and len(order) == 18
    assert [(r["run_id"], r["batch_size"]) for r in rows] == [(n, b) for n in "ABC" for b in (1, 2)]
    assert [r["latency_ms_per_batch"] for r in rows if r["batch_size"] == 1] == [6, 4, 5]    # medians of (1,6,8) (2,4,9) (3,5,7)


def write_run(tmp_path, name, preds, split="val", gates=False, checkpoint_inference=True):
    suite = E.load_suite(E.REPO / "configs/corruptions/eval_suite.yaml")
    run = tmp_path / name
    groups = [("clean", -1)] + [(f, i) for f,s in suite["families"].items()
                                if split == "test" or s["group"] == "seen" for i in range(3)]
    rows = [dict(image_id=f"c{y}/one.jpg", y_true=y, y_pred=preds[y], condition=f, level_idx=i)
            for f,i in groups for y in range(2)]
    if gates:
        for row in rows:
            row["gates"] = [.2, .3, .5]
    report = E.evaluate_predictions(rows, suite, ["c0", "c1"], include_unseen=split == "test")
    report["suite_fingerprint"] = "fixture"
    metadata = {"data_kind": "real", "split": split, "run_id": run.name, "design_frozen": split == "test",
                "image_coverage_checked": True, "split_list_canonical": True,
                "checkpoint_inference": checkpoint_inference,
                "checkpoint_sha256": f"sha-{name}" if checkpoint_inference else None,
                **{k: {"sha256": k} for k in ["classes", "suite", "split_list"]}}
    E.write_reports(report, rows, run, split, metadata)


def make_reports(tmp_path, split="val"):
    for model, preds in [("B2", [0, 0]), ("P", [0, 1])]:
        for seed in (42, 123):
            write_run(tmp_path, f"{model}_seed{seed}", preds, split, gates=model == "P")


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
    figures = out / "paper/figures"
    make_figures.generate(tmp_path, "test", figures, "P", "B2")
    assert (figures / "confusion_seen.pdf").is_file() and (figures / "confusion_unseen.pdf").is_file()
    with (figures / "per_class_change.csv").open() as stream:
        assert {"delta_seen_f1_pp", "delta_unseen_f1_pp"} <= set(next(csv.DictReader(stream)))


def test_final_test_report_refuses_csv_scored_runs(tmp_path):
    make_reports(tmp_path, "test")
    path = tmp_path / "P_seed42/eval_test.json"
    payload = json.loads(path.read_text())
    payload["metadata"].update(checkpoint_inference=False, checkpoint_sha256=None)
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checkpoint"):
        aggregate_results.aggregate(tmp_path, "test", tmp_path / "final")


def test_csv_scoring_never_claims_the_runs_checkpoint(tmp_path):
    run = tmp_path / "B0_seed42"
    run.mkdir()
    (run / "best.pt").write_bytes(b"weights that did not produce the CSV")
    E.evaluate(run, predictions_path=E.REPO / "examples/tv4/predictions.csv",
               classes_path=E.REPO / "examples/tv4/classes.txt", allow_partial=True, data_kind="synthetic_smoke")
    meta = json.loads((run / "eval_val.json").read_text())["metadata"]
    assert not meta["checkpoint_inference"] and meta["checkpoint_sha256"] is None


def test_variant_runs_are_listed_separately_and_bad_names_fail(tmp_path):
    make_reports(tmp_path)
    write_run(tmp_path, "B2_lam12_seed42", [0, 1])               # lambda-grid variant scoring higher than B2
    out = tmp_path / "out"
    aggregate_results.aggregate(tmp_path, "val", out)
    with (out / "tables/main_results.csv").open() as stream:
        b2 = next(r for r in csv.DictReader(stream) if r["model_id"] == "B2")
    assert float(b2["clean_accuracy_mean_pct"]) == 50 and b2["n_seeds"] == "2"   # variant not mixed in
    with (out / "tables/variant_runs.csv").open() as stream:
        variant = next(csv.DictReader(stream))
    assert (variant["run_id"], variant["model_id"], variant["variant"]) == ("B2_lam12_seed42", "B2", "lam12")
    assert float(variant["clean_accuracy_pct"]) == 100
    assert stats.compare(tmp_path, "val", "P", "B2", 201, 12)["seeds"] == [42, 123]
    write_run(tmp_path, "b2-seed7", [0, 0])
    with pytest.raises(ValueError, match="Model"):
        aggregate_results.aggregate(tmp_path, "val", tmp_path / "out2")


def test_variant_scored_under_another_suite_is_refused(tmp_path):
    """A lambda-grid run evaluated under an older corruption suite must not appear next to current runs."""
    make_reports(tmp_path)
    write_run(tmp_path, "B2_lam12_seed42", [0, 1])
    path = tmp_path / "B2_lam12_seed42/eval_val.json"
    payload = json.loads(path.read_text())
    payload["metadata"]["suite"]["sha256"] = "older-suite"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="variant run differs"):
        aggregate_results.aggregate(tmp_path, "val", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    # Readers of the main matrix only (statistics, figures) are unaffected.
    assert stats.compare(tmp_path, "val", "P", "B2", 201, 12)["seeds"] == [42, 123]


def test_a_laptop_does_not_start_the_training_servers_workers(monkeypatch):
    monkeypatch.setattr(E.platform, "system", lambda: "Windows")
    assert [E.loader_workers(None, 16), E.loader_workers(None, 0), E.loader_workers(6, 16)] == [2, 0, 6]
    monkeypatch.setattr(E.platform, "system", lambda: "Linux")
    assert E.loader_workers(None, 16) == 16


def test_experiment_index_matches_config_names():
    """Run IDs, model IDs and config names agree, so every planned run is accepted by the report."""
    import yaml
    from rgmfa.engine.reports import MODELS, RUN_NAME

    with (E.REPO / "experiments/index.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        match = RUN_NAME.fullmatch(row["run_id"])
        assert match and match["model"] == row["model_id"] in MODELS, row["run_id"]
        assert int(match["seed"]) == int(row["training_seed"]), row["run_id"]
        config = yaml.safe_load((E.REPO / row["config_path"]).read_text(encoding="utf-8"))
        assert config["name"] == row["model_id"], row["config_path"]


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
    assert (out / "paper/architecture/rgmfa_overview.pdf").is_file()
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
        payload["metadata"]["suite"]["sha256"] = E.text_sha256(suite_path)
        path.write_text(json.dumps(payload))
    make_figures.generate(tmp_path, "val", out / "paper/figures", "P", "B2", data_root=tmp_path)
    with (out / "paper/figures/gate_distribution.csv").open() as stream:
        gate = next(csv.DictReader(stream))
    assert float(gate["mean"]) == pytest.approx(.2)
    assert float(gate["sd"]) == pytest.approx(0)
    for name in ("severity", "families", "confusion_seen", "gates", "errors"):
        assert (out / f"paper/figures/{name}.pdf").stat().st_size > 1000
    assert not (out / "paper/figures/confusion_unseen.pdf").exists()       # no unseen family before the freeze
    with (out / "paper/figures/per_class_change.csv").open() as stream:
        assert "delta_unseen_f1_pp" not in next(csv.DictReader(stream))
    path = tmp_path / "P_seed42/predictions_val.npz"
    with np.load(path) as saved:
        arrays = dict(saved)
    arrays["predictions"][0, 0] = 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="align|IDs|digest"):
        stats.compare(tmp_path, "val", "P", "B2", 201, 12)
