"""scripts/run_test.py: the test split is scored once per frozen run, from the frozen weights, showing no score."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

from rgmfa.engine.evaluator import design_frozen
from scripts import run_test

ROOT = Path(__file__).resolve().parents[1]
SHA = lambda data: hashlib.sha256(data).hexdigest()
FILES = {"best.pt": b"weights", "config.yaml": b"config", "meta.json": b"meta"}
KEYS = [("clean", -1)] + [(f, i) for f in ("noise", "blur", "jpeg", "motion", "haze") for i in range(3)]


def report(run, split, correct=90, **meta):
    cells = KEYS if split == "test" else KEYS[:10]
    return {"full_suite_complete": split == "test", "summary": {"clean_accuracy": 0.987654},
            "conditions": [{"condition": c, "level_idx": i, "n_samples": 100, "accuracy": correct / 100,
                            "confusion_matrix": [[correct, 100 - correct]]} for c, i in cells],
            "metadata": {"split": split, "run_id": run, "design_frozen": True, "code_dirty": False,
                         "checkpoint_sha256": SHA(FILES["best.pt"]), "config.yaml": {"sha256": SHA(b"config")},
                         "meta.json": {"sha256": SHA(b"meta")}, **meta}}


class Hub:
    """The stored runs, with the frozen input files; records downloads and commits."""

    def __init__(self):
        self.files = {f"molab/{run}/{name}": data for run in run_test.RUNS for name, data in FILES.items()}
        self.revisions, self.commits, self.fail_commits = set(), [], 0

    def whoami(self): return {"name": "tester"}

    def auth_check(self, repo_id, write=False): return None

    def list_repo_files(self, repo_id): return list(self.files)

    def hf_hub_download(self, repo_id, filename, revision, local_dir):
        self.revisions.add(revision)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[filename])

    def create_commit(self, repo_id, operations, commit_message):
        if self.fail_commits:
            self.fail_commits -= 1
            raise PermissionError("no network")                       # not retried, so the test does not wait
        self.commits.append(commit_message)
        self.files.update({op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in operations})


@pytest.fixture
def world(tmp_path, monkeypatch, capsys):
    repo = tmp_path / "repo"
    for run in run_test.RUNS:
        (repo / "runs" / run).mkdir(parents=True)
        (repo / "runs" / run / "eval_val.json").write_text(json.dumps(report(run, "val")), encoding="utf-8")
    (repo / "data/splits").mkdir(parents=True)
    (repo / "data/splits/test.txt").write_text("\n".join(f"c/{i}.jpg" for i in range(100)), encoding="utf-8")
    module = types.ModuleType("huggingface_hub")
    module.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
        path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    state = types.SimpleNamespace(hub=Hub(), scored=[], report=report, work=tmp_path / "work")
    monkeypatch.setattr(run_test, "REPO", repo)
    monkeypatch.setattr(run_test.hf_runs, "api", lambda: state.hub)

    def evaluate(command):
        folder, split = Path(command[command.index("--run") + 1]), command[command.index("--split") + 1]
        if any((folder / name).exists() for name in (*run_test.outputs(split), f".eval_{split}.lock")):
            return types.SimpleNamespace(returncode=2)                  # as the real evaluator
        state.scored.append((folder.name, split))
        for name in run_test.outputs(split):
            (folder / name).write_bytes(b"x")
        (folder / f"eval_{split}.json").write_text(json.dumps(state.report(folder.name, split)), encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_test.subprocess, "run", evaluate)

    def start(*args):
        monkeypatch.setattr(sys, "argv", ["run_test.py", "--runs-dir", str(state.work), "--data-root", "images", *args])
        code = ""
        try:
            run_test.main()
        except SystemExit as stop:
            code = str(stop.code)
        return capsys.readouterr().out, code

    state.start = start
    return state


def test_every_run_is_scored_once_stored_once_and_no_score_is_shown(world):
    out, code = world.start()
    assert code == "" and "test evaluation of 21 runs complete" in out
    assert world.scored == [(run, "test") for run in run_test.RUNS]
    assert world.hub.revisions == {run_test.REVISION}
    assert sorted(world.hub.files)[:7] == [f"molab/A0_seed123/{n}" for n in
        ("best.pt", "config.yaml", "eval_test.json", "eval_test_conditions.csv", "eval_test_per_class.csv", "meta.json",
         "predictions_test.npz")]
    assert "98.7" not in out and "0.98" not in out and "90" not in out
    shutil.rmtree(world.work)                                           # a new session: nothing is left on the machine
    out, code = world.start()
    assert code == "" and out.count("[skip]") == 21 and len(world.scored) == len(world.hub.commits) == 21


def test_a_changed_checkpoint_is_not_scored_and_the_other_runs_go_on(world):
    world.hub.files["molab/B2_seed42/best.pt"] = b"other weights"
    out, code = world.start("--runs", "B2_seed42", "P_seed42")
    assert world.scored == [("P_seed42", "test")] and "FAILED runs ['B2_seed42']" in code
    assert "best.pt is not the file" in out


@pytest.mark.parametrize("change, message", [
    (dict(code_dirty=True), "uncommitted code"), (dict(design_frozen=False), "the design is not frozen"),
    (dict(checkpoint_sha256="0" * 64), "another checkpoint"), (dict(run_id="B2_seed42"), "wrong split or run")])
def test_a_report_that_breaks_the_protocol_is_not_stored(world, change, message):
    world.report = lambda run, split: report(run, split, **change)
    out, code = world.start("--runs", "P_seed42")
    assert message in out and "P_seed42" in code and not world.hub.commits


def test_an_incomplete_suite_is_not_stored(world):
    def incomplete(run, split):
        full = report(run, split)
        full["conditions"] = full["conditions"][:15]
        return full
    world.report = incomplete
    assert "not all 16 conditions" in world.start("--runs", "P_seed42")[0] and not world.hub.commits


def test_a_failed_upload_is_repeated_without_scoring_again(world):
    world.hub.fail_commits = 1
    assert "P_seed42" in world.start("--runs", "P_seed42")[1]
    assert world.start("--runs", "P_seed42")[1] == ""
    assert world.scored == [("P_seed42", "test")] and world.hub.commits == ["molab/P_seed42: test evaluation"]


def test_a_start_cut_off_while_writing_is_repeated(world):
    folder = world.work / "test/molab/P_seed42"
    folder.mkdir(parents=True)
    for leftover in ("predictions_test.npz", "eval_test.json", ".eval_test.lock"):
        (folder / leftover).write_bytes(b"half")
    assert world.start("--runs", "P_seed42")[1] == ""
    assert len(world.hub.commits) == 1 and not (folder / ".eval_test.lock").exists()


def test_rehearsal_compares_with_the_committed_validation_and_stores_nothing(world):
    for _ in range(2):                                                  # the job can be started again in one session
        out, code = world.start("--rehearse", "--runs", "P_seed42")
        assert code == "" and "10 of 10 conditions identical" in out
    world.report = lambda run, split: report(run, split, correct=89)
    out, code = world.start("--rehearse", "--runs", "P_seed42")
    assert "accuracy differs by up to 1.000 pp" in out and "P_seed42" in code
    assert {split for _, split in world.scored} == {"val"} and not world.hub.commits


def test_the_job_is_the_one_in_the_design_freeze():
    assert design_frozen() and len(set(run_test.RUNS)) == 21
    freeze = next(line for line in (ROOT / "docs/decisions.md").read_text(encoding="utf-8").splitlines()
                  if "DESIGN FREEZE:" in line and line.startswith("| 20"))
    assert run_test.REVISION in freeze and "all 21 runs" in freeze
    for run in run_test.RUNS:
        meta = json.loads((ROOT / "runs" / run / "eval_val.json").read_text(encoding="utf-8"))["metadata"]
        assert meta["checkpoint_sha256"] and meta["config.yaml"]["sha256"] and meta["meta.json"]["sha256"], run
