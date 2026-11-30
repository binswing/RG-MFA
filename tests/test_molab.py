"""The molab tooling that can be checked without molab or Hugging Face: install constraints and verdict,
background jobs, storing runs (with a fake Hugging Face API) and the run matrix's --variant / --hf-repo."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import yaml

from rgmfa.utils.config import config_changes
from scripts import hf_runs, run_matrix
from scripts.molab import check_env, install

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- install.py

def test_lock_constraints_drop_the_torch_build_and_pip_options():
    lock = ("--extra-index-url https://download.pytorch.org/whl/cu126\n# comment\ncolorama==0.4.6\n"
            "numpy==2.5.4\nPillow==13.0.0  # pixels\ntorch==2.14.1+cu126\ntorchvision==0.29.1+cu126\n"
            "nvidia-cudnn-cu12==9.1\ntriton==3.0\nopencv_python_headless==5.0.0.93\n")
    assert install.lock_constraints(lock) == ["colorama==0.4.6", "numpy==2.5.4", "Pillow==13.0.0",
                                              "opencv_python_headless==5.0.0.93"]
    assert install.locked_versions(lock) == {"colorama": "0.4.6", "numpy": "2.5.4", "pillow": "13.0.0",
                                             "opencv-python-headless": "5.0.0.93"}


def test_the_real_lock_pins_the_pixel_packages_and_keeps_no_torch():
    text = (REPO / "requirements-lock.txt").read_text(encoding="utf-8")
    locked = install.locked_versions(text)
    assert set(install.PIXEL_PACKAGES) <= set(locked)
    assert not any(name in locked for name in install.TORCH_PACKAGES)


LOCKED = {"pillow": "13.0.0", "opencv-python-headless": "5.0.0.93", "numpy": "2.5.4"}


def state(version="2.11.0+cu130", cuda="13.0", path="/base/torch", **packages):
    return {"packages": {"torch": "2.11.0", **LOCKED, **packages},
            "torch": {"version": version, "cuda": cuda, "path": path}}


def test_install_verdict():
    before = {"packages": {"torch": "2.11.0", "numpy": "2.1.0"}, "torch": state()["torch"]}
    code, message = install.verdict(before, state(torchvision="0.26.0"), 0, LOCKED)
    assert code == 0 and "torchvision 0.26.0" in message                  # torchvision added: fine
    code, message = install.verdict(before, state(path="/tmp/uv-venv/torch"), 0, LOCKED)
    assert code == 0 and "own copy" in message                            # what molab does: same build, new copy

    for changed in (state(version="2.11.0+cu126", cuda="12.6"), state(version="2.14.1+cu130"),
                    {"packages": {}, "torch": None}):
        code, message = install.verdict(before, changed, 0, LOCKED)
        assert code == 1 and "Stop here" in message
    code, message = install.verdict(before, state(pillow="12.0.0"), 0, LOCKED)
    assert code == 1 and "pillow" in message and "corrupted pixels" in message
    code, message = install.verdict(before, state(), 1, LOCKED)
    assert code == 1 and "torch is unchanged" in message


def test_check_env_knows_the_protocol_fingerprint():
    assert check_env.EXPECTED_FINGERPRINT in (REPO / "docs/protocol.md").read_text(encoding="utf-8")


def test_check_env_ignores_a_placeholder_disk_size(monkeypatch):
    usage = lambda free: (lambda path: types.SimpleNamespace(total=free, used=0, free=free))  # noqa: E731
    monkeypatch.setattr(check_env.shutil, "disk_usage", usage(500 * 2**30))
    assert check_env.free_disk_gib("/tmp") == 500
    monkeypatch.setattr(check_env.shutil, "disk_usage", usage(8589934586 * 2**30))           # molab, 30/11
    assert check_env.free_disk_gib("/tmp") is None


# ---------------------------------------------------------------- job.py

def job(*args):
    script = REPO / "scripts" / "molab" / "job.py"
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True)


def test_job_runs_in_the_background_and_is_never_started_twice(tmp_path, monkeypatch):
    marker = tmp_path / "stop"
    monkeypatch.setenv("HF_TOKEN", "hf_NOT_A_REAL_TOKEN")
    program = ("import pathlib, sys, time\n"
               "print('working hf_NOT_A_REAL_TOKEN', flush=True)\n"
               f"while not pathlib.Path({str(marker)!r}).exists(): time.sleep(0.2)\n"
               "print('finishing', flush=True)\n"
               "sys.exit(7)\n")
    common = ("--name", "demo", "--dir", tmp_path / "jobs")

    assert "never started" in job("status", *common).stdout
    first = job("start", *common, "--wait", 3, "--", sys.executable, "-c", program)
    assert first.returncode == 0 and "RUNNING" in first.stdout and "working" in first.stdout, first.stdout + first.stderr
    assert "hf_NOT_A_REAL_TOKEN" not in first.stdout and "***HF_TOKEN***" in first.stdout

    second = job("start", *common, "--wait", 3, "--", sys.executable, "-c", program)   # what a re-run cell does
    assert "already running, so nothing was started" in second.stdout
    log = tmp_path / "jobs" / "demo.log"
    assert log.read_text().count("=== job demo: started") == 1

    marker.write_text("")
    for _ in range(100):
        if "ended" in log.read_text():
            break
        time.sleep(0.2)
    text = log.read_text()
    assert "finishing" in text and "exit code 7" in text
    assert "not running" in job("status", *common).stdout
    assert "nothing to stop" in job("stop", *common).stdout


def test_job_stop_ends_a_running_job(tmp_path):
    common = ("--name", "sleeper", "--dir", tmp_path / "jobs")
    started = job("start", *common, "--wait", 2, "--", sys.executable, "-c",
                  "import time; print('up', flush=True); time.sleep(600)")
    assert "RUNNING" in started.stdout, started.stdout + started.stderr
    stopped = job("stop", *common)
    assert "not running" in stopped.stdout, stopped.stdout + stopped.stderr


def test_job_start_reports_a_command_that_fails_at_once(tmp_path):
    failed = job("start", "--name", "broken", "--dir", tmp_path / "jobs", "--wait", 20, "--",
                 sys.executable, "-c", "raise SystemExit('no data on disk')")
    assert failed.returncode == 1 and "ended within" in failed.stdout
    assert "no data on disk" in failed.stdout and "exit code 1" in failed.stdout


# ---------------------------------------------------------------- hf_runs.py (fake Hugging Face)

class FakeHub:
    """Records commits; the repo starts with a laptop run (B2_seed42/) and one molab run."""

    def __init__(self, files=("B2_seed42/best.pt", "molab/B0_seed42/best.pt", "molab/B0_seed42/log.csv"),
                 fail_commits=0):
        self.files, self.commits, self.fail_commits = list(files), [], fail_commits
        self.sources = {}                                          # path in the repo -> local file, for downloads

    def whoami(self):
        return {"name": "tester"}

    def auth_check(self, repo_id, write=False):
        return None

    def list_repo_files(self, repo_id):
        return list(self.files)

    def create_commit(self, repo_id, operations, commit_message):
        if self.fail_commits:
            self.fail_commits -= 1
            raise ConnectionError("network down")
        self.commits.append((commit_message, sorted(op.path_in_repo for op in operations)))
        self.files += [op.path_in_repo for op in operations]
        self.sources.update({op.path_in_repo: op.path_or_fileobj for op in operations})

    def hf_hub_download(self, repo_id, filename):
        if filename not in self.sources:
            raise FileNotFoundError(filename)                      # the real API raises EntryNotFoundError
        return self.sources[filename]

    def store(self, run: Path, prefix="molab/"):
        """A run that some earlier job stored."""
        for file in run.iterdir():
            self.files.append(f"{prefix}{run.name}/{file.name}")
            self.sources[f"{prefix}{run.name}/{file.name}"] = str(file)


@pytest.fixture
def fake_hub_module(monkeypatch):
    """huggingface_hub is not a dependency on the laptops or in CI; only its CommitOperationAdd is used."""
    module = types.ModuleType("huggingface_hub")
    module.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
        path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


def finished_run(root: Path, name: str, *overrides: str) -> Path:
    """A trained and evaluated run; its config.yaml is the one train.py writes for `name` with `overrides`."""
    run = root / name
    run.mkdir(parents=True)
    for file in ("best.pt", "last.pt", "eval_val.json", "log.csv", "meta.json", "predictions_val.npz"):
        (run / file).write_bytes(b"x")
    model, seed = name.split("_")[0], int(name.rsplit("seed", 1)[1])
    cfg = {**run_matrix.run_config(run_matrix.experiment_configs()[model], list(overrides), seed), "run_id": name}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return run


def test_stored_runs_reads_one_folder_level(fake_hub_module):
    hub = FakeHub()
    assert hf_runs.stored_runs(hub, "r") == {"B2_seed42", "molab"}
    assert hf_runs.stored_runs(hub, "r", "molab/") == {"B0_seed42"}


def test_push_stores_everything_but_last_pt_in_one_commit_and_never_overwrites(tmp_path, fake_hub_module):
    hub = FakeHub()
    run = finished_run(tmp_path, "B2_seed42")
    hf_runs.push(hub, run, "r", "molab/")                         # B2_seed42/ exists, molab/B2_seed42/ does not
    (message, paths), = hub.commits
    assert message == "molab/B2_seed42"
    assert paths == sorted(f"molab/B2_seed42/{f}" for f in
                           ("best.pt", "config.yaml", "eval_val.json", "log.csv", "meta.json", "predictions_val.npz"))
    with pytest.raises(hf_runs.RunExists):
        hf_runs.push(hub, run, "r", "molab/")
    with pytest.raises(hf_runs.RunExists):                        # the laptop's run is never overwritten
        hf_runs.push(hub, run, "r", "")
    (run / "eval_val.json").unlink()
    with pytest.raises(ValueError, match="not finished"):
        hf_runs.push(hub, run, "r", "other/")


def test_push_retries_a_network_error(tmp_path, fake_hub_module, monkeypatch):
    monkeypatch.setattr(hf_runs.time, "sleep", lambda s: None)
    hub = FakeHub(fail_commits=2)
    hf_runs.push(hub, finished_run(tmp_path, "B1_seed42"), "r", "molab/")
    assert len(hub.commits) == 1


def test_stored_config_is_read_back_and_a_missing_file_is_not_retried(tmp_path, fake_hub_module, monkeypatch):
    hub = FakeHub()
    hub.store(finished_run(tmp_path, "B2_seed42", "train.consistency_lambda=4.0"))
    assert hf_runs.stored_config(hub, "B2_seed42", "r", "molab/")["train"]["consistency_lambda"] == 4.0
    monkeypatch.setattr(hf_runs.time, "sleep", lambda s: pytest.fail("a missing file is not a network error"))
    with pytest.raises(FileNotFoundError):
        hf_runs.stored_config(hub, "B0_seed42", "r", "molab/")   # stored without a config.yaml


# ---------------------------------------------------------------- run_matrix.py

def matrix(monkeypatch, capsys, *args, on_train=None):
    """Run run_matrix.main() with train.py/evaluate.py faked; on_train(command) may return train.py's exit code."""
    calls = []

    def fake_run(command, check=False):
        calls.append(command)
        code = on_train(command) if on_train and command[1].endswith("train.py") else 0
        return subprocess.CompletedProcess(command, code if isinstance(code, int) else 0)

    monkeypatch.setattr(run_matrix.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_matrix.py", *map(str, args)])
    monkeypatch.setattr(sys, "path", list(sys.path))               # main() puts scripts/ on it
    try:
        run_matrix.main()
        code = 0
    except SystemExit as exit_:
        code = exit_.code
    captured = capsys.readouterr()
    return calls, captured.out + captured.err, code                # argparse errors go to stderr


def test_variant_names_the_run_and_reaches_train_py(monkeypatch, capsys, tmp_path):
    calls, _, _ = matrix(monkeypatch, capsys, "--configs", "B2", "--seeds", "42", "--runs-dir", tmp_path,
                         "--variant", "lam12", "--set", "train.consistency_lambda=12.0")
    train, evaluate = calls
    assert train[train.index("--variant") + 1] == "lam12" and train[-2:] == ["--set", "train.consistency_lambda=12.0"]
    assert evaluate[evaluate.index("--run") + 1] == str(tmp_path / "B2_lam12_seed42")
    _, _, code = matrix(monkeypatch, capsys, "--configs", "B2", "--variant", "Lam_12")
    assert code == 2


def test_hf_repo_skips_stored_runs_and_pushes_each_new_one(monkeypatch, capsys, tmp_path, fake_hub_module):
    hub = FakeHub(files=())
    hub.store(finished_run(tmp_path / "earlier", "B0_seed42", "data.root=/tmp/old-session", "data.num_workers=16"))
    monkeypatch.setattr(hf_runs, "api", lambda: hub)
    monkeypatch.setitem(sys.modules, "hf_runs", hf_runs)           # run_matrix imports it from scripts/
    finished_run(tmp_path, "B1_seed42")                           # trained before, upload failed: pushed now

    calls, out, code = matrix(monkeypatch, capsys, "--configs", "B0", "B1", "B2", "--seeds", "42",
                              "--runs-dir", tmp_path, "--hf-repo", "r", "--hf-prefix", "molab/",
                              on_train=lambda command: finished_run(tmp_path, "B2_seed42"))
    assert code == 0
    assert "[skip] B0_seed42: stored in r/molab/B0_seed42/" in out
    assert [Path(c[1]).name for c in calls] == ["train.py", "evaluate.py"]      # only B2 is trained
    assert calls[0][calls[0].index("--config") + 1].endswith("B2_aug_js.yaml")
    assert [message for message, _ in hub.commits] == ["molab/B1_seed42", "molab/B2_seed42"]

    hub.fail_commits = 99
    monkeypatch.setattr(hf_runs.time, "sleep", lambda s: None)
    finished_run(tmp_path, "B0_seed123")
    _, out, code = matrix(monkeypatch, capsys, "--configs", "B0", "--seeds", "123", "--runs-dir", tmp_path,
                          "--hf-repo", "r", "--hf-prefix", "molab/")
    assert "UPLOAD FAILED" in out and code != 0


def test_a_failed_run_is_neither_evaluated_nor_stored_and_the_next_run_goes_on(monkeypatch, capsys, tmp_path,
                                                                               fake_hub_module):
    hub = FakeHub(files=())
    monkeypatch.setattr(hf_runs, "api", lambda: hub)
    monkeypatch.setitem(sys.modules, "hf_runs", hf_runs)

    def train(command):                                            # B0 fails, as on molab on 30/11; B1 trains
        if command[command.index("--config") + 1].endswith("B0_resnet18.yaml"):
            return 1
        finished_run(tmp_path, "B1_seed42")
        return 0

    calls, out, code = matrix(monkeypatch, capsys, "--configs", "B0", "B1", "--seeds", "42", "--runs-dir", tmp_path,
                              "--hf-repo", "r", "--hf-prefix", "molab/", on_train=train)
    assert [Path(c[1]).name for c in calls] == ["train.py", "train.py", "evaluate.py"]
    assert calls[1][calls[1].index("--config") + 1].endswith("B1_aug.yaml")
    assert "[fail] B0_seed42: train.py ended with exit code 1; going on with the next run" in out
    assert [message for message, _ in hub.commits] == ["molab/B1_seed42"]
    assert "FAILED runs ['B0_seed42']" in code


def test_a_run_trained_with_another_config_is_neither_skipped_nor_stored(monkeypatch, capsys, tmp_path,
                                                                        fake_hub_module):
    """molab, 30/11: job 02 ran after a failed pull, and its B2_seed42 was job 01's lambda = 4 run (lambda = 1 now)."""
    hub = FakeHub(files=())
    hub.store(finished_run(tmp_path / "earlier", "A1_seed42", "train.consistency_lambda=4.0"))
    hub.store(finished_run(tmp_path / "earlier", "A2_seed42"))
    monkeypatch.setattr(hf_runs, "api", lambda: hub)
    monkeypatch.setitem(sys.modules, "hf_runs", hf_runs)
    runs = tmp_path / "runs"
    finished_run(runs, "B2_seed42", "train.consistency_lambda=4.0")
    finished_run(runs, "B1_seed42", "data.root=/elsewhere", "data.num_workers=16", "eval.batch_size=512")

    calls, out, code = matrix(monkeypatch, capsys, "--configs", "B1", "B2", "A1", "A2", "P", "--seeds", "42",
                              "--runs-dir", runs, "--hf-repo", "r", "--hf-prefix", "molab/",
                              on_train=lambda command: finished_run(runs, "P_seed42"))
    assert [Path(c[1]).name for c in calls] == ["train.py", "evaluate.py"]           # only P is trained
    assert calls[0][calls[0].index("--config") + 1].endswith("P_rgmfa.yaml")
    assert f"[fail] {runs / 'B2_seed42'}: trained with another config (train.consistency_lambda: 4.0 -> 1.0)" in out
    assert ("[fail] A1_seed42: r/molab/A1_seed42/ was trained with another config "
            "(train.consistency_lambda: 4.0 -> 1.0)") in out
    assert "[skip] A2_seed42: stored in r/molab/A2_seed42/" in out
    assert [message for message, _ in hub.commits] == ["molab/B1_seed42", "molab/P_seed42"]  # machine keys may differ
    assert "FAILED runs ['B2_seed42', 'A1_seed42']" in code


def test_config_changes_lists_every_difference_but_the_ignored_keys():
    old = {"train": {"consistency_lambda": 4.0, "epochs": 25, "resume": True}, "data": {"root": "/a"}, "seed": 42}
    new = {"train": {"consistency_lambda": 1.0, "epochs": 25, "amp": True}, "data": {"root": "/b"}, "seed": 42.0}
    assert config_changes(old, new, [("data", "root")]) == [
        "train.amp: (unset) -> True", "train.consistency_lambda: 4.0 -> 1.0", "train.resume: True -> (unset)"]
    assert config_changes(old, json.loads(json.dumps(old))) == []
    assert config_changes({"model": {"a": 1}}, {"model": 1}) == ["model: {'a': 1} -> 1"]


def test_hf_repo_refuses_a_runs_dir_inside_the_repo(monkeypatch, capsys, fake_hub_module):
    """The repo's runs/ holds the laptop runs' committed files: train.py refuses those folders (molab, 30/11)."""
    monkeypatch.setattr(hf_runs, "api", lambda: pytest.fail("the hub must not be contacted"))
    calls, out, code = matrix(monkeypatch, capsys, "--configs", "B2", "--runs-dir", REPO / "runs",
                              "--hf-repo", "r", "--hf-prefix", "molab/")
    assert code == 2 and calls == [] and "--runs-dir outside the repo" in out


def test_hf_prefix_needs_a_repo_and_a_slash(monkeypatch, capsys):
    assert matrix(monkeypatch, capsys, "--configs", "B2", "--hf-prefix", "molab/")[2] == 2
    assert matrix(monkeypatch, capsys, "--configs", "B2", "--hf-repo", "r", "--hf-prefix", "molab")[2] == 2
