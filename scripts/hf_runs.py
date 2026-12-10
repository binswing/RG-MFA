"""Store finished runs in the team's Hugging Face repo and list the ones already there.

    python scripts/hf_runs.py check                                   # can this token write to the repo?
    python scripts/hf_runs.py list --prefix molab/                    # the runs stored under molab/
    python scripts/hf_runs.py push runs/B2_lam1_seed42 --prefix molab/

A run is stored as <prefix><run>/ with every file of its folder except last.pt (the resume state; best.pt is
the model), in one commit: all of its files appear, or none. A run folder that already exists in the repo is
never written again, so a run trained on one machine never overwrites one trained on another.
scripts/run_matrix.py --hf-repo pushes each run as soon as it is evaluated and skips the stored ones.

Getting a stored run back (laptop, with `hf auth login` done once):
    hf download DL-261/rgmfa-runs --include "molab/B2_lam1_seed42/*" --exclude "*.pt" --local-dir <folder>

The token comes from HF_TOKEN (a molab secret) or `hf auth login`, and is never printed.
Owner: TV3.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ID = "DL-261/rgmfa-runs"
NOT_STORED = {"last.pt"}                   # the resume state: 3x the size of best.pt and of no use once a run ends
FINISHED = ("best.pt", "eval_val.json")    # a run is pushed only when it is trained and evaluated


NOT_RETRIED = ("RepositoryNotFoundError", "GatedRepoError", "EntryNotFoundError", "RemoteEntryNotFoundError",
               "FileNotFoundError")       # about the repo or the file, not the network: trying again cannot help


class RunExists(RuntimeError):
    """The run's folder is already in the repo."""


def api():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # progress bars would flood the notebook
    from huggingface_hub import HfApi

    return HfApi()          # reads HF_TOKEN or the token saved by `hf auth login`


def retried(call, what: str, attempts: int = 4, wait: float = 5.0):
    """Run `call`; on an error that is not about the repo itself, wait and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except (RunExists, ValueError, PermissionError):
            raise
        except Exception as err:  # noqa: BLE001 - network errors come in many types
            if type(err).__name__ in NOT_RETRIED or attempt == attempts:
                raise
            delay = wait * 2 ** (attempt - 1)
            print(f"  {what} failed ({type(err).__name__}); attempt {attempt + 1} of {attempts} in {delay:.0f} s",
                  flush=True)
            time.sleep(delay)


def check(client, repo_id: str = REPO_ID) -> str:
    """Fail unless the token can write to the repo. Returns the account name."""
    name = retried(lambda: client.whoami(), "whoami").get("name")
    try:
        retried(lambda: client.auth_check(repo_id, write=True), f"checking {repo_id}")
    except TypeError:                                   # an older huggingface_hub: read access only
        retried(lambda: client.auth_check(repo_id), f"checking {repo_id}")
    except Exception as err:  # noqa: BLE001
        raise PermissionError(f"the token of {name} cannot write to {repo_id} ({type(err).__name__})") from None
    return name


def stored_runs(client, repo_id: str = REPO_ID, prefix: str = "") -> set[str]:
    """Names of the run folders under `prefix` in the repo."""
    files = retried(lambda: client.list_repo_files(repo_id), f"listing {repo_id}")
    return {path[len(prefix):].split("/", 1)[0] for path in files
            if path.startswith(prefix) and "/" in path[len(prefix):]}


def stored_config(client, run: str, repo_id: str = REPO_ID, prefix: str = "") -> dict:
    """The config.yaml of a stored run, as the trainer wrote it."""
    import yaml

    path = retried(lambda: client.hf_hub_download(repo_id=repo_id, filename=f"{prefix}{run}/config.yaml"),
                   f"reading {prefix}{run}/config.yaml")
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_files(run_dir: Path) -> dict[str, Path]:
    """{path inside the run folder: file} of everything that is stored."""
    return {f.relative_to(run_dir).as_posix(): f for f in sorted(run_dir.rglob("*"))
            if f.is_file() and f.name not in NOT_STORED and not f.name.endswith(".part")}


def push(client, run_dir: Path, repo_id: str = REPO_ID, prefix: str = "", stored: set[str] | None = None) -> int:
    """Upload a finished run as <prefix><run>/ in one commit. Returns the number of bytes."""
    from huggingface_hub import CommitOperationAdd

    run_dir = Path(run_dir)
    missing = [name for name in FINISHED if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"{run_dir} is not finished: no {', '.join(missing)}")
    if (run_dir.name in stored) if stored is not None else (run_dir.name in stored_runs(client, repo_id, prefix)):
        raise RunExists(f"{prefix}{run_dir.name}/ is already in {repo_id}; it is never overwritten")
    files = run_files(run_dir)

    def commit():                                       # the operations are built again for every attempt
        operations = [CommitOperationAdd(path_in_repo=f"{prefix}{run_dir.name}/{name}", path_or_fileobj=str(path))
                      for name, path in files.items()]
        return client.create_commit(repo_id, operations, commit_message=f"{prefix}{run_dir.name}")

    retried(commit, f"uploading {prefix}{run_dir.name}")
    return sum(path.stat().st_size for path in files.values())


def add_files(client, run_dir: Path, names: list[str], repo_id: str, prefix: str, message: str) -> int:
    """Add files to a run that is already stored, in one commit; a stored file is never replaced. Returns bytes."""
    from huggingface_hub import CommitOperationAdd

    run_dir = Path(run_dir)
    missing = [name for name in names if not (run_dir / name).is_file()]
    if missing:
        raise ValueError(f"{run_dir}: no {', '.join(missing)}")
    files = {f"{prefix}{run_dir.name}/{name}": run_dir / name for name in names}

    def commit():
        present = sorted(set(client.list_repo_files(repo_id)) & set(files))
        if present:
            raise RunExists(f"already in {repo_id}, never overwritten: {', '.join(present)}")
        operations = [CommitOperationAdd(path_in_repo=path, path_or_fileobj=str(file)) for path, file in files.items()]
        return client.create_commit(repo_id, operations, commit_message=message)

    retried(commit, f"uploading {prefix}{run_dir.name}")
    return sum(path.stat().st_size for path in files.values())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["check", "list", "push"])
    p.add_argument("runs", nargs="*", type=Path, help="push: run folders")
    p.add_argument("--repo", default=REPO_ID)
    p.add_argument("--prefix", default="", help="folder in the repo, e.g. molab/ (with the slash)")
    a = p.parse_args()
    if a.prefix and not a.prefix.endswith("/"):
        p.error("--prefix must end with /")
    client = api()
    if a.action == "check":
        print(f"token of {check(client, a.repo)} can write to {a.repo}")
        return 0
    stored = stored_runs(client, a.repo, a.prefix)
    if a.action == "list":
        print(f"{len(stored)} runs under {a.repo}/{a.prefix}:")
        print("\n".join(f"  {name}" for name in sorted(stored)))
        return 0
    if not a.runs:
        p.error("push needs at least one run folder")
    for run_dir in a.runs:
        size = push(client, run_dir, a.repo, a.prefix, stored)
        stored.add(run_dir.name)
        print(f"[push] {run_dir} -> {a.repo}/{a.prefix}{run_dir.name}/ ({size / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
