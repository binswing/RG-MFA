"""Trainer (TV3 phase 2): B0/B2/P on a tiny synthetic RESISC45-like folder, CPU only, no downloads."""
import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from rgmfa.engine import evaluator as E
from rgmfa.engine import trainer as T
from rgmfa.utils.config import load_config
from rgmfa.utils.seed import seed_everything
from rgmfa.data.splits import write_lines

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["alpha", "beta", "gamma"]


@pytest.fixture
def mini(tmp_path, skip_fingerprint_check):
    """3 classes x 6 JPEGs; per class 4 train / 1 val / 1 test (synthetic: no suite fingerprint check)."""
    rng = np.random.default_rng(0)
    root, splits = tmp_path / "imgs", tmp_path / "splits"
    ids = {"train": [], "val": [], "test": []}
    for c in CLASSES:
        (root / c).mkdir(parents=True)
        for k in range(1, 7):
            Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(root / c / f"{c}_{k:03d}.jpg")
            ids["train" if k <= 4 else "val" if k == 5 else "test"].append(f"{c}/{c}_{k:03d}.jpg")
    splits.mkdir()
    write_lines(splits / "classes.txt", CLASSES)
    for s, v in ids.items():
        write_lines(splits / f"{s}.txt", sorted(v))
    return root, splits


def config(mini, name, *extra):
    root, splits = mini
    cfg = load_config(REPO / f"configs/experiments/{name}", [
        f"data.root={root.as_posix()}", f"data.splits_dir={splits.as_posix()}", "data.num_classes=3",
        "data.image_size=64", "data.num_workers=0", "model.weights=null", "train.epochs=2",
        "train.batch_size=4", "eval.batch_size=8", *extra])
    cfg["device"] = "cpu"
    return cfg


def log_rows(run):
    with (run / "log.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_b0_trains_logs_and_its_checkpoint_loads_in_the_evaluator(mini, tmp_path):
    run = tmp_path / "runs/B0_seed42"
    result = T.train(config(mini, "B0_resnet18.yaml"), 42, run)
    rows = log_rows(run)
    assert [r["epoch"] for r in rows] == ["0", "1"] and rows[0]["train_js"] == "" and rows[0]["train_gate_bal"] == ""
    assert all(0 <= float(r["val_selection"]) <= 1 for r in rows)
    assert result["best_selection"] == max(float(r["val_selection"]) for r in rows)
    model, cfg = E.load_checkpoint(run / "best.pt", "cpu")          # TV4's strict, offline loader
    assert cfg["name"] == "B0" and cfg["seed"] == 42 and cfg["run_id"] == "B0_seed42" and not model.training
    meta = json.loads((run / "meta.json").read_text())
    assert meta["epochs_done"] == 2 and meta["best_epoch"] == result["best_epoch"]
    assert (run / "config.yaml").is_file() and (run / "last.pt").is_file()
    with pytest.raises(FileExistsError):                             # a finished run is never overwritten
        T.train(config(mini, "B0_resnet18.yaml", "train.resume=false"), 42, run)


def test_two_view_js_run_resumes_to_the_same_weights(mini, tmp_path, monkeypatch):
    cfg = config(mini, "B2_aug_js.yaml")
    T.train(cfg, 7, tmp_path / "straight")

    calls = {"n": 0}
    real_validate = T.validate

    def interrupt_on_second_epoch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(T, "validate", interrupt_on_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        T.train(cfg, 7, tmp_path / "resumed")
    monkeypatch.setattr(T, "validate", real_validate)
    assert len(log_rows(tmp_path / "resumed")) == 1
    T.train(cfg, 7, tmp_path / "resumed")

    a, b = (torch.load(tmp_path / d / "last.pt", weights_only=True)["state_dict"] for d in ("straight", "resumed"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    rows = log_rows(tmp_path / "resumed")
    assert [r["epoch"] for r in rows] == ["0", "1"] and float(rows[0]["train_js"]) > 0
    assert rows[0]["train_gate_bal"] == ""                                     # B2 has no gate
    with pytest.raises(ValueError, match="different config"):
        T.train(config(mini, "B2_aug_js.yaml", "train.consistency_lambda=12.0"), 7, tmp_path / "resumed")


def test_p_logs_gates_and_agreement(mini, tmp_path):
    run = tmp_path / "P_seed42"
    T.train(config(mini, "P_rgmfa.yaml", "train.epochs=1"), 42, run)
    row = log_rows(run)[0]
    gates = [float(row[f"gate_l{i}"]) for i in (2, 3, 4)]
    assert sum(gates) == pytest.approx(1, abs=1e-4) and float(row["gate_entropy"]) > 0
    assert all(row[f"agreement_l{i}"] != "" for i in (2, 3, 4)) and float(row["agreement_std"]) >= 0
    assert 0 <= float(row["train_gate_bal"]) <= math.log(3) + 1e-6           # P trains with the balance term


@pytest.mark.parametrize(("name", "overrides", "message"), [
    ("P_rgmfa.yaml", ["train.gate_balance_weight=-0.1"], ">= 0"),
    ("B2_aug_js.yaml", ["train.gate_balance_weight=0.25"], "no gate"),
    ("A1_uniform.yaml", ["train.gate_balance_weight=0.25"], "no gate"),
    ("P_rgmfa.yaml", ["train.two_view=false", "train.consistency_lambda=0.0"], "two_view"),
])
def test_gate_balance_weight_is_only_accepted_where_it_is_trained(name, overrides, message):
    with pytest.raises(ValueError, match=message):
        T._check_cfg(load_config(REPO / f"configs/experiments/{name}", overrides))


def test_a2_and_p_share_the_gate_balance_weight():
    """decisions.md 2026-11-30: beta = 0.25 for both gated models (protocol section 4: same method, same budget)."""
    weights = {}
    for name in ("A2_gate.yaml", "P_rgmfa.yaml"):
        cfg = load_config(REPO / f"configs/experiments/{name}")
        T._check_cfg(cfg)
        weights[cfg["name"]] = cfg["train"]["gate_balance_weight"]
    assert weights == {"A2": 0.25, "P": 0.25}


def test_condition_stack_batches_never_mix_conditions(mini):
    from rgmfa.data.dataset import condition_datasets

    sets = condition_datasets(config(mini, "B0_resnet18.yaml"), "val")
    stack = T.ConditionStack(sets)
    batches, counts = stack.batches(2)
    assert len(stack) == 30 and list(counts) == list(sets) and sum(counts.values()) == len(batches)
    start = 0
    for key, n in counts.items():
        for batch in batches[start:start + n]:
            assert {stack[i]["image_id"] for i in batch} <= set(sets[key].image_ids)
        start += n
    jpeg = list(sets).index(("jpeg", 2))
    assert torch.equal(stack[jpeg * 3 + 1]["image"], sets[("jpeg", 2)][1]["image"])


def test_lr_schedule_warms_up_then_decays_to_zero():
    assert T.lr_factor(0, 100, 10) == pytest.approx(0.1)
    assert T.lr_factor(9, 100, 10) == pytest.approx(1.0)
    assert T.lr_factor(10, 100, 10) == pytest.approx(1.0)
    assert T.lr_factor(55, 100, 10) == pytest.approx(0.5)
    assert T.lr_factor(100, 100, 10) == pytest.approx(0.0, abs=1e-12)


def test_load_config_merges_base_and_types_overrides(tmp_path):
    cfg = load_config(REPO / "configs/experiments/B2_aug_js.yaml", ["train.batch_size=16", "train.lr_head=1e-3",
                                                                    "data.train_fraction=0.25"])
    assert "_base_" not in cfg and cfg["name"] == "B2" and cfg["model"]["backbone"] == "resnet18"
    assert cfg["train"]["two_view"] is True and cfg["train"]["epochs"] == 25           # from base.yaml
    assert cfg["train"]["batch_size"] == 16 and cfg["train"]["lr_head"] == pytest.approx(1e-3)
    assert cfg["data"]["train_fraction"] == 0.25
    with pytest.raises(KeyError, match="unknown key"):
        load_config(REPO / "configs/experiments/B0_resnet18.yaml", ["train.batchsize=16"])
    (tmp_path / "a.yaml").write_text("_base_: b.yaml\nx: 1\n")
    (tmp_path / "b.yaml").write_text("_base_: a.yaml\n")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "a.yaml")


def test_seeded_runs_start_from_the_same_model():
    from rgmfa.models import build_model

    seed_everything(3)
    a = build_model({"fusion": "agreement_gate", "weights": None}).state_dict()
    seed_everything(3)
    b = build_model({"fusion": "agreement_gate", "weights": None}).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
