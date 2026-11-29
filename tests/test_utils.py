import shutil
import subprocess

import pytest
import torch

from rgmfa.engine.trainer import param_groups
from rgmfa.models import build_model
from rgmfa.utils.runlog import collect_meta, git_dirty
from rgmfa.utils.seed import seed_everything


def test_seed_everything_repeats_draws():
    seed_everything(7)
    a = torch.randn(5)
    seed_everything(7)
    assert torch.equal(a, torch.randn(5))


def test_param_groups_split_backbone_and_head():
    m = build_model({"fusion": "layer4", "weights": None})
    groups = {g["name"]: g for g in param_groups(m, 1e-4, 5e-4)}
    n_head = sum(p.numel() for p in groups["head"]["params"])
    assert n_head == 512 * 45 + 45 and groups["head"]["lr"] == 5e-4
    total = sum(p.numel() for p in m.parameters())
    assert sum(p.numel() for p in groups["backbone"]["params"]) == total - n_head


def test_collect_meta_has_core_fields():
    meta = collect_meta()
    for k in ("time_utc", "git_commit", "python", "torch", "torchvision", "cuda", "gpu", "packages"):
        assert k in meta


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_git_dirty_ignores_run_outputs_but_not_new_code(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-q", "-m", "init")
    assert git_dirty(tmp_path) is False
    for out in ("runs/B0_seed42/log.csv", "results/tables/t.csv"):
        (tmp_path / out).parent.mkdir(parents=True)
        (tmp_path / out).write_text("epoch\n")
    assert git_dirty(tmp_path) is False
    (tmp_path / "b.py").write_text("y = 2\n")
    assert git_dirty(tmp_path) is True
    (tmp_path / "b.py").unlink()
    (tmp_path / "a.py").write_text("x = 2\n")
    assert git_dirty(tmp_path) is True


def _lf_and_crlf_copies(tmp_path, source):
    text = source.read_bytes().replace(b"\r\n", b"\n")
    lf, crlf = tmp_path / "lf" / source.name, tmp_path / "crlf" / source.name
    for path, data in ((lf, text), (crlf, text.replace(b"\n", b"\r\n"))):
        path.parent.mkdir()
        path.write_bytes(data)
    return lf, crlf


def test_text_sha256_ignores_line_endings(tmp_path):
    """Git checks configs out with CRLF on Windows and LF on Linux/Kaggle; their recorded hash must not differ."""
    from rgmfa.data.splits import file_sha256, text_sha256
    from rgmfa.engine.evaluator import REPO
    lf, crlf = _lf_and_crlf_copies(tmp_path, REPO / "configs/corruptions/eval_suite.yaml")
    assert file_sha256(lf) != file_sha256(crlf)
    assert text_sha256(lf) == text_sha256(crlf) == file_sha256(lf)


def test_run_meta_records_both_corruption_configs():
    from rgmfa.data.splits import text_sha256
    from rgmfa.engine.evaluator import REPO
    from rgmfa.utils.config import load_config
    meta = collect_meta(load_config(str(REPO / "configs/experiments/B2_aug_js.yaml")))
    suite, train = REPO / meta["eval_suite"]["path"], REPO / meta["train_corruption"]["path"]
    assert meta["eval_suite"]["sha256"] == text_sha256(suite) and meta["eval_suite"]["version"] >= 2
    assert meta["train_corruption"]["sha256"] == text_sha256(train) and meta["train_corruption"]["version"] >= 3
    assert "train_corruption" not in collect_meta(load_config(str(REPO / "configs/experiments/B0_resnet18.yaml")))


def test_evaluator_suite_hash_is_the_same_for_crlf_and_lf(tmp_path):
    """Runs scored on a Windows checkout and on Linux must be combinable by reports.read_runs."""
    import json
    from rgmfa.engine import evaluator as E
    lf, crlf = _lf_and_crlf_copies(tmp_path, E.REPO / "configs/corruptions/eval_suite.yaml")
    digests = []
    for suite in (lf, crlf):
        run = tmp_path / f"TV4_smoke_{suite.parent.name}"
        E.evaluate(run, suite_path=suite, predictions_path=E.REPO / "examples/tv4/predictions.csv",
                   classes_path=E.REPO / "examples/tv4/classes.txt", allow_partial=True, data_kind="synthetic_smoke")
        digests.append(json.loads((run / "eval_val.json").read_text())["metadata"]["suite"]["sha256"])
    assert digests[0] == digests[1]
