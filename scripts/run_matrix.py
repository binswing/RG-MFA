"""Run configs x seeds (train + val eval); skips the runs that are already trained with the same config.

Each run is `scripts/train.py` (resumes from last.pt when interrupted) followed by
`scripts/evaluate.py --checkpoint best.pt --split val`, in separate processes. Configs are named by
their `name:` field (B0, B1, B2, A0, A1, A1c, A2, P, X). --variant names runs outside the main matrix
(train.py), e.g. the lambda grid. A run that fails does not stop the matrix: the next run starts, and
the exit code is 1 at the end, with the failed runs listed.

A run is skipped only when it was trained with the config it would get now (its config.yaml against the
config file plus --set; the machine settings data.root, data.num_workers, eval.batch_size and train.resume
may differ). A finished run with another config is a failed run: it is neither skipped nor stored, and the
[fail] line names the settings that differ. So a run trained before a config change can never pass for the
new one (molab, 30/11: job 02 stored a lambda = 4 run as the lambda = 1 B2_seed42).

With --hf-repo (molab, scripts/molab/README.md) every run is stored in that Hugging Face repo under
<--hf-prefix><run>/ as soon as it is evaluated (scripts/hf_runs.py), and a run already stored there with
the same config is skipped, so the matrix carries on in a new session. A failed upload does not stop the
matrix either; starting the matrix again in the same session uploads the run. --hf-repo needs a --runs-dir outside the
repo: the repo's runs/ holds the committed small files of the laptop runs, so train.py would refuse
those folders, and only runs trained on this machine may be stored.

Owner: TV3.  Usage:
    python scripts/run_matrix.py --configs B0 B1 B2 A0 A1 A2 P --seeds 42
    python scripts/run_matrix.py --configs B2 A2 P --seeds 123 2026 --set data.num_workers=2
    python scripts/run_matrix.py --configs B2 --seeds 42 --variant lam12 --set train.consistency_lambda=12.0
    python scripts/run_matrix.py --configs B2 --seeds 42 --runs-dir /tmp/rgmfa-runs \\
        --hf-repo DL-261/rgmfa-runs --hf-prefix molab/
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from rgmfa.engine.trainer import RESUME_FREE_KEYS
from rgmfa.utils.config import config_changes, load_config

VARIANT = re.compile(r"[a-z][a-z0-9.]*")       # as scripts/train.py
# Settings a finished run may differ in: the machine ones (a resumed run may change them too) and run_id, which
# names the folder (a run renamed on Hugging Face keeps its old run_id inside).
MACHINE_KEYS = (*RESUME_FREE_KEYS, ("run_id",), ("device",))


def experiment_configs() -> dict[str, Path]:
    """{config name: path} for configs/experiments/*.yaml."""
    out = {}
    for path in sorted((REPO / "configs/experiments").glob("*.yaml")):
        name = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("name")
        if name:
            out[name] = path
    return out


def run_name(name: str, seed: int, variant: str | None) -> str:
    return f"{name}_{variant}_seed{seed}" if variant else f"{name}_seed{seed}"


def run_config(path: Path, overrides: list[str], seed: int) -> dict:
    """The config.yaml that train.py would write for this run (rgmfa.engine.trainer.train)."""
    cfg = load_config(path, overrides)
    cfg["seed"] = int(seed)
    return json.loads(json.dumps(cfg, default=str))


def changed(trained: dict | None, now: dict) -> str:
    """'' when a trained run's config is the one it would get now, else the settings that differ."""
    if not isinstance(trained, dict):
        return "no config.yaml"
    return "; ".join(config_changes(trained, now, MACHINE_KEYS))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--variant", help="run outside the main matrix, e.g. lam12 (lowercase letters, digits, dots)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--hf-repo", help="store every evaluated run in this Hugging Face repo, e.g. DL-261/rgmfa-runs")
    p.add_argument("--hf-prefix", default="", help="folder in --hf-repo, e.g. molab/ (with the slash)")
    p.add_argument("--dry-run", action="store_true", help="print the commands only (no training, no Hugging Face)")
    a = p.parse_args()
    known = experiment_configs()
    unknown = [c for c in a.configs if c not in known]
    if unknown:
        p.error(f"unknown configs {unknown}; known: {sorted(known)}")
    if a.variant and not VARIANT.fullmatch(a.variant):
        p.error(f"--variant {a.variant!r}: lowercase letters, digits and dots, starting with a letter")
    if a.hf_prefix and not (a.hf_repo and a.hf_prefix.endswith("/")):
        p.error("--hf-prefix needs --hf-repo and must end with /")
    if a.hf_repo and Path(a.runs_dir).resolve().is_relative_to(REPO):
        p.error(f"--hf-repo needs a --runs-dir outside the repo ({REPO}): its runs/ holds the committed "
                "files of the laptop runs. On molab: --runs-dir /tmp/rgmfa-runs")

    client, stored, failed, upload_failed = None, set(), [], []
    if a.hf_repo and not a.dry_run:
        sys.path.insert(0, str(SCRIPTS))                 # hf_runs.py sits next to this script
        import hf_runs

        client = hf_runs.api()
        print(f"[hf] token of {hf_runs.check(client, a.hf_repo)} can write to {a.hf_repo}", flush=True)
        stored = hf_runs.stored_runs(client, a.hf_repo, a.hf_prefix)

    python = sys.executable
    for name in a.configs:
        for seed in a.seeds:
            run = Path(a.runs_dir) / run_name(name, seed, a.variant)
            where = f"{a.hf_repo}/{a.hf_prefix}{run.name}/"
            try:
                now = run_config(known[name], a.set, seed)
            except (ValueError, KeyError, OSError) as err:
                p.error(f"{name}: {err}")
            if run.name in stored:
                try:
                    diff = changed(hf_runs.stored_config(client, run.name, a.hf_repo, a.hf_prefix), now)
                except Exception as err:  # noqa: BLE001 - e.g. the network; the next runs go on
                    diff = f"its config.yaml could not be read: {type(err).__name__}: {err}"
                if diff:
                    failed.append(run.name)
                    print(f"[fail] {run.name}: {where} was trained with another config ({diff}); it is not "
                          f"trained again. Rename it there to a variant ({name}_<variant>_seed{seed}) first",
                          flush=True)
                else:
                    print(f"[skip] {run.name}: stored in {where}", flush=True)
                continue
            if (run / "best.pt").is_file() and (run / "eval_val.json").is_file():
                config = run / "config.yaml"
                diff = changed(yaml.safe_load(config.read_text(encoding="utf-8")) if config.is_file() else None, now)
                if diff:
                    failed.append(run.name)
                    print(f"[fail] {run}: trained with another config ({diff}); it is neither trained again "
                          "nor stored. Move the folder away, or train into another --runs-dir", flush=True)
                    continue
                print(f"[skip] {run}: trained and evaluated", flush=True)
            else:
                commands = [
                    [python, str(REPO / "scripts/train.py"), "--config", str(known[name]), "--seed", str(seed),
                     "--runs-dir", a.runs_dir] + (["--variant", a.variant] if a.variant else [])
                    + (["--set", *a.set] if a.set else []),
                    [python, str(REPO / "scripts/evaluate.py"), "--run", str(run), "--checkpoint", "best.pt",
                     "--split", "val"],
                ]
                code = 0
                for command in commands:
                    print("[run] " + " ".join(command), flush=True)
                    if not a.dry_run:
                        code = subprocess.run(command).returncode
                        if code != 0:
                            break
                if code != 0:
                    failed.append(run.name)
                    print(f"[fail] {run.name}: {Path(command[1]).name} ended with exit code {code}; "
                          "going on with the next run", flush=True)
                    continue
            if a.hf_repo:
                print(f"[push] {run} -> {where}", flush=True)
                if a.dry_run:
                    continue
                try:
                    size = hf_runs.push(client, run, a.hf_repo, a.hf_prefix, stored)
                    stored.add(run.name)
                    print(f"[push] done, {size / 2**20:.1f} MiB", flush=True)
                except Exception as err:  # noqa: BLE001 - the next runs go on; this one is uploaded on the next start
                    upload_failed.append(run.name)
                    print(f"[push] UPLOAD FAILED for {run.name}: {type(err).__name__}: {err}", flush=True)
    problems = []
    if failed:
        problems.append(f"FAILED runs {failed}: see the [fail] lines and the traceback above each")
    if upload_failed:
        problems.append(f"UPLOAD FAILED for {upload_failed}: start the matrix again in this session to upload them")
    if problems:
        sys.exit("; ".join(problems))


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
