"""Run a long command on molab as a background job that outlives the notebook cell (scripts/molab/README.md).

    python scripts/molab/job.py start  --name lamgrid --dir storage/jobs -- python scripts/run_matrix.py ...
    python scripts/molab/job.py status --name lamgrid --dir storage/jobs
    python scripts/molab/job.py stop   --name lamgrid --dir storage/jobs

`start` detaches the command from the cell: it keeps running when the cell has finished and the tab is
closed. Everything the command prints goes to <dir>/<name>.log, with a line when it starts and a line with
the exit code when it ends. The log lasts only as long as the molab session; the lasting record of a run is
its folder in the Hugging Face repo (scripts/hf_runs.py).

`start` is safe to repeat. marimo re-runs cells on its own, so while a job of this name is running, `start`
starts nothing and prints the status instead. Starting again after the job has ended is allowed:
scripts/run_matrix.py skips the runs that are already stored.

Owner: TV3 (ported from the molab tooling of binswing/LiDAR_seg_test).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SECRET_VARIABLES = ("GITHUB_TOKEN", "HF_TOKEN")


def mask_secrets(text: str) -> str:
    """Replace the value of every secret environment variable with ***NAME*** before it is printed or saved."""
    for name in SECRET_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            text = text.replace(value, f"***{name}***")
    return text


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def paths(folder: Path, name: str) -> tuple[Path, Path]:
    return folder / f"{name}.log", folder / f"{name}.job.json"


def alive(pid: int, name: str) -> bool:
    """Is the job runner with this pid and name still running? (A new session may reuse the number.)"""
    if pid <= 0:
        return False
    if Path("/proc/self").exists():  # Linux (molab)
        try:
            arguments = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            return False
        return any(a.endswith(b"job.py") for a in arguments) and b"_run" in arguments and name.encode() in arguments
    if os.name == "nt":  # laptop tests only
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out.split()
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_job(folder: Path, name: str) -> dict | None:
    record = paths(folder, name)[1]
    return json.loads(record.read_text(encoding="utf-8")) if record.exists() else None


def tail(log: Path, lines: int) -> list[str]:
    if not log.exists():
        return []
    with open(log, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 200_000))
        text = f.read().decode("utf-8", errors="replace")
    return [mask_secrets(line) for line in text.splitlines()[-lines:]]


def print_status(folder: Path, name: str, lines: int) -> bool:
    """Print what is known about the job. Returns True if it is running."""
    log, _ = paths(folder, name)
    job = read_job(folder, name)
    if job is None:
        print(f"job {name}: never started (no record in {folder})")
        return False
    running = alive(job["pid"], name)
    print(f"job {name}: {'RUNNING' if running else 'not running'}; last start {job['started_utc']} (pid {job['pid']}); "
          f"now {now()}; log {log}")
    shown = tail(log, lines)
    if shown:
        print(f"--- last {len(shown)} lines of the log ---")
        print("\n".join(shown))
    return running


def run(folder: Path, name: str, command: list[str]) -> int:
    """The detached job runner: runs the command, and writes its start and its end into the log."""
    log, _ = paths(folder, name)
    started = time.time()
    with open(log, "ab") as out:
        def note(text: str) -> None:
            out.write(f"=== job {name}: {text} ===\n".encode())
            out.flush()

        note(f"started {now()}, pid {os.getpid()}: {mask_secrets(' '.join(command))}")
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})

        def on_signal(signum, _frame):
            note(f"signal {signal.Signals(signum).name} at {now()}; stopping the command")
            child.terminate()

        for signal_name in ("SIGTERM", "SIGHUP", "SIGINT"):
            if hasattr(signal, signal_name):  # SIGHUP does not exist on Windows
                signal.signal(getattr(signal, signal_name), on_signal)
        code = child.wait()
        note(f"ended {now()}, exit code {code}, ran {(time.time() - started) / 60:.1f} min")
    return code


def stop(pid: int) -> None:
    """End the job runner and everything it started (the command and its DataLoader workers)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(os.getpgid(pid), signal.SIGTERM)  # the runner leads its own process group


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["start", "status", "stop", "_run"])
    parser.add_argument("--name", required=True, help="one word; a second job of the same name is never started")
    parser.add_argument("--dir", type=Path, required=True, help="folder for the log and the job record")
    parser.add_argument("--lines", type=int, default=25, help="how many log lines to show")
    parser.add_argument("--wait", type=float, default=30.0, help="start: seconds to watch the new job before returning")
    arguments, command = sys.argv[1:], []
    if "--" in arguments:  # everything after the first -- is the command to run
        split = arguments.index("--")
        arguments, command = arguments[:split], arguments[split + 1:]
    args = parser.parse_args(arguments)
    folder = args.dir.resolve()

    if args.action == "_run":
        return run(folder, args.name, command)

    if args.action == "status":
        print_status(folder, args.name, args.lines)
        return 0

    job = read_job(folder, args.name)
    running = job is not None and alive(job["pid"], args.name)

    if args.action == "stop":
        if not running:
            print(f"job {args.name} is not running; nothing to stop")
            return 0
        stop(job["pid"])
        for _ in range(60):
            if not alive(job["pid"], args.name):
                break
            time.sleep(0.5)
        print_status(folder, args.name, args.lines)
        return 0

    # start
    if running:
        print(f"job {args.name} is already running, so nothing was started.")
        print_status(folder, args.name, args.lines)
        return 0
    if not command:
        parser.error("start needs a command after --")
    folder.mkdir(parents=True, exist_ok=True)
    runner = [sys.executable, str(Path(__file__).resolve()), "_run", "--name", args.name, "--dir", str(folder),
              "--", *command]
    # start_new_session detaches the runner from this cell, so it outlives the cell and the tab
    proc = subprocess.Popen(runner, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, cwd=os.getcwd())
    paths(folder, args.name)[1].write_text(json.dumps({"pid": proc.pid, "started_utc": now(), "cwd": os.getcwd(),
                                                       "command": mask_secrets(" ".join(command))}), encoding="utf-8")
    print(f"job {args.name} started (pid {proc.pid}). Watching it for {args.wait:.0f} s ...", flush=True)
    deadline = time.time() + args.wait
    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.5)
    running = print_status(folder, args.name, args.lines)
    if running:
        print(f"\nThe job runs in the background. This cell can finish and the tab can be closed. "
              f"Look at it any time with cell 6.")
        return 0
    print(f"\nThe job ended within {args.wait:.0f} s. If that was not expected, the log above says why.")
    return 0 if proc.poll() == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
