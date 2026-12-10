"""The notebook cells in scripts/molab/README.md, run through marimo with the shell and the network faked.

molab notebooks are marimo notebooks. marimo allows each name to be defined in one cell only and decides the
run order from which cell uses which name. This checks that the README cells form a valid marimo notebook,
that a full run issues the commands in a workable order, that a failed step stops the steps after it, and
that no secret reaches the output. Skipped where marimo is not installed (CI): `pip install marimo` to run it.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("marimo")

REPO = Path(__file__).resolve().parents[1]
README = REPO / "scripts" / "molab" / "README.md"
CLONE_DIR = "/tmp/RG-MFA"
SECRETS = {"GITHUB_TOKEN": "github_pat_NOT_A_REAL_TOKEN", "HF_TOKEN": "hf_NOT_A_REAL_TOKEN"}


def readme_cells() -> list[str]:
    return re.findall(r"```python\n(# cell \d+.*?)```", README.read_text(encoding="utf-8"), flags=re.S)


def load_notebook(folder: Path):
    """Turn the README cells into a marimo notebook file and import it."""
    blocks = "\n".join(f"```python {{.marimo}}\n{cell}```\n" for cell in readme_cells())
    (folder / "nb.md").write_text(f"---\ntitle: molab cells\n---\n\n{blocks}", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "marimo", "convert", str(folder / "nb.md"), "-o", str(folder / "nb.py")],
                   check=True, capture_output=True)
    spec = importlib.util.spec_from_file_location("molab_cells_notebook", folder / "nb.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The notebook plus a fake shell, GitHub and /tmp: commands are recorded, and a clone 'creates' the repo."""
    app = load_notebook(tmp_path)  # needs the real subprocess, so it comes before the fakes
    state = SimpleNamespace(app=app, commands=[], cloned=False, clone_fails=False, failing=None)

    class FakeProcess:
        def __init__(self, cmd, cwd):
            state.commands.append((cmd, cwd))
            self.stdout = iter(["a line that repeats the secrets " + " ".join(SECRETS.values()) + "\n"])
            self.returncode = 0
            if cmd.startswith("git clone"):
                state.cloned = not state.clone_fails
                self.returncode = 128 if state.clone_fails else 0
            elif state.failing and state.failing in cmd:
                self.returncode = 3

        def wait(self):
            return self.returncode

    real_popen = subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        """Fake only the notebook's own shell commands; processes that libraries start stay real."""
        if isinstance(cmd, str) and kwargs.get("shell"):
            return FakeProcess(cmd, kwargs.get("cwd"))
        return real_popen(cmd, *args, **kwargs)

    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda path: state.cloned if path == CLONE_DIR else real_isdir(path))
    monkeypatch.setattr(urllib.request, "urlopen", lambda request: SimpleNamespace(status=200))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, f"  {value}\n")
    return state


def position(commands, text):
    return next(i for i, cmd in enumerate(commands) if text in cmd)


def test_readme_has_the_six_cells():
    assert [cell.split(":")[0] for cell in readme_cells()] == [f"# cell {n}" for n in range(1, 7)]


def test_first_run_clones_then_runs_every_step_in_order(world, capsys):
    world.app.run()  # raises if a name is defined in two cells or the cells depend on each other in a circle
    out = capsys.readouterr().out
    commands = [cmd for cmd, _ in world.commands]
    assert commands[0].startswith("git clone https://x-access-token:") and commands[0].endswith(CLONE_DIR)
    assert all(cwd == CLONE_DIR for _, cwd in world.commands[1:])
    assert commands.count("git fetch origin && git reset --hard origin/master") == 1    # a pull cannot fail on a
    steps = ["install.py", "download_data.py", "verify_data.py", "check_env.py",        # leftover file (30/11)
             "git rev-parse HEAD", "-m pytest", "job.py start"]
    assert [position(commands, s) for s in steps] == sorted(position(commands, s) for s in steps)
    start = commands[position(commands, "job.py start")]
    assert "--hf-repo DL-261/rgmfa-runs --hf-prefix molab/" in start
    rehearsal, test = start.split(" && ")                              # job 05: the test split only after a rehearsal
    assert "run_test.py" in rehearsal and "--rehearse" in rehearsal
    assert "run_test.py" in test and "--rehearse" not in test and "--runs " not in test
    runs_dirs = set(re.findall(r"--runs-dir (\S+)", start))            # not the clone's runs/ (molab, 30/11)
    assert start.count("--runs-dir") == start.count("run_test.py") and len(runs_dirs) == 1
    assert not runs_dirs.pop().startswith(CLONE_DIR)
    assert "job.py status" in " ".join(commands)
    names = {re.search(r"job\.py (?:start|status) --name (\S+)", c)[1] for c in commands if "job.py" in c}
    assert len(names) == 1                                 # cell 6 looks at the job that cell 5 starts
    for secret in SECRETS.values():                        # no secret reaches the output
        assert secret not in out
    assert "***" in out and "GitHub accepts the token: 200" in out


@pytest.mark.parametrize("failing", ["install.py", "download_data.py", "verify_data.py", "check_env.py",
                                     "git rev-parse HEAD", "-m pytest"])   # rev-parse: the clone is not at master
def test_a_failed_step_stops_the_job(world, capsys, failing):
    world.failing = failing
    world.app.run()
    commands = " ".join(cmd for cmd, _ in world.commands)
    assert "job.py start" not in commands and "[exit code 3]" in capsys.readouterr().out
    assert "job.py status" in commands                     # cell 6 still shows the state


def test_later_runs_do_not_clone_again(world, capsys):
    world.cloned = True
    world.app.run()
    assert world.commands and not any(cmd.startswith("git clone") for cmd, _ in world.commands)
    assert SECRETS["GITHUB_TOKEN"] not in capsys.readouterr().out


def test_nothing_runs_when_the_clone_fails(world, capsys):
    world.clone_fails = True
    world.app.run()
    out = capsys.readouterr().out
    assert len(world.commands) == 1 and "[exit code 128]" in out
    assert out.count(f"not run: {CLONE_DIR} does not exist") >= 3
