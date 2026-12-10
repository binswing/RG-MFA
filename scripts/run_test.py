"""Score the frozen runs once on the test split and store each result in the team's Hugging Face repo.

    python scripts/run_test.py --runs-dir /tmp/rgmfa-test --data-root <images> --rehearse --runs P_seed42
    python scripts/run_test.py --runs-dir /tmp/rgmfa-test --data-root <images>

The runs and the checkpoint revision are those of the DESIGN FREEZE entry in docs/decisions.md. For every run:
best.pt, config.yaml and meta.json are downloaded at that revision and compared with the sha256 in the committed
runs/<run>/eval_val.json; scripts/evaluate.py --split test scores it; the report is checked (16 conditions, every test
image, frozen design, committed code); its four files are added to <prefix><run>/ in one commit.

The test split is used once. A run whose eval_test.json is already stored is skipped, a stored file is never replaced,
and no score is printed, so nobody sees a result before all runs are scored. A run that was scored but not uploaded is
uploaded by the next start without scoring it again.

--rehearse scores the same checkpoints on validation instead, compares every condition with the committed eval_val.json
and stores nothing. Run it first: it shows that this machine reproduces the known results before the test split is used.

Owner: TV3. On molab: scripts/molab/README.md, cell 5.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from rgmfa.engine.evaluator import design_frozen, file_sha256
from scripts import hf_runs

REVISION = "c20486b753cd2790193100c2b8d7e5fec1b9667b"                    # DL-261/rgmfa-runs at the design freeze
RUNS = [f"{model}_seed{seed}" for model in ("B2", "A2", "P", "B0", "B1", "A0", "A1") for seed in (42, 123, 2026)]
INPUTS = ("best.pt", "config.yaml", "meta.json")
TOLERANCE = 0.001                           # rehearsal: accuracy per condition, i.e. at most 6 of the 6,296 val images


def outputs(split: str) -> list[str]:
    return [f"eval_{split}.json", f"eval_{split}_conditions.csv", f"eval_{split}_per_class.csv",
            f"predictions_{split}.npz"]


def read_report(folder: Path, split: str) -> dict:
    return json.loads((folder / f"eval_{split}.json").read_text(encoding="utf-8"))


def fetch(client, run: str, root: Path, repo_id: str, prefix: str) -> Path:
    """Download one frozen run and check it against the committed validation report. Returns its folder."""
    recorded = read_report(REPO / "runs" / run, "val")["metadata"]
    expected = {"best.pt": recorded["checkpoint_sha256"],
                **{name: recorded[name]["sha256"] for name in ("config.yaml", "meta.json")}}
    for name in INPUTS:
        target = root / prefix / run / name
        if not target.is_file():
            hf_runs.retried(lambda: client.hf_hub_download(repo_id=repo_id, filename=f"{prefix}{run}/{name}",
                                                           revision=REVISION, local_dir=str(root)),
                            f"downloading {prefix}{run}/{name}")
        if file_sha256(target) != expected[name]:
            raise ValueError(f"{name} is not the file that the committed validation report was made from")
    return root / prefix / run


def score(folder: Path, split: str, data_root: str, workers: int) -> None:
    """Run evaluate.py in its own process. It refuses a folder that holds results, so leftovers of an earlier
    rehearsal, or of a start that was cut off while it wrote the files, are removed first."""
    for name in (*outputs(split), f".eval_{split}.lock"):
        (folder / name).unlink(missing_ok=True)
    command = [sys.executable, str(REPO / "scripts/evaluate.py"), "--run", str(folder), "--checkpoint", "best.pt",
               "--split", split, "--data-root", data_root, "--workers", str(workers)]
    print("[run] " + " ".join(command), flush=True)
    code = subprocess.run(command).returncode
    if code != 0:
        raise RuntimeError(f"evaluate.py ended with exit code {code}")


def check_test(report: dict, run: str) -> None:
    """A complete, frozen test evaluation of this run's checkpoint by committed code."""
    meta = report["metadata"]
    n_test = len((REPO / "data/splits/test.txt").read_text(encoding="utf-8").split())
    problems = [text for ok, text in (
        (meta["split"] == "test" and meta["run_id"] == run, "wrong split or run"),
        (meta["design_frozen"], "the design is not frozen"),
        (report["full_suite_complete"] and len(report["conditions"]) == 16, "not all 16 conditions"),
        (all(c["n_samples"] == n_test for c in report["conditions"]), f"not {n_test} images in every condition"),
        (meta["checkpoint_sha256"] == read_report(REPO / "runs" / run, "val")["metadata"]["checkpoint_sha256"],
         "another checkpoint"),
        (not meta["code_dirty"], "uncommitted code"),
    ) if not ok]
    if problems:
        raise ValueError("; ".join(problems))


def check_rehearsal(report: dict, run: str) -> str:
    """Compare a validation re-evaluation with the committed one, condition by condition."""
    cells = list(zip(report["conditions"], read_report(REPO / "runs" / run, "val")["conditions"], strict=True))
    if any((a["condition"], a["level_idx"], a["n_samples"]) != (b["condition"], b["level_idx"], b["n_samples"])
           for a, b in cells):
        raise ValueError("the conditions differ from the committed validation report")
    same = sum(a["confusion_matrix"] == b["confusion_matrix"] for a, b in cells)
    worst = max(abs(a["accuracy"] - b["accuracy"]) for a, b in cells)
    if worst > TOLERANCE:
        raise ValueError(f"accuracy differs by up to {100 * worst:.3f} pp from the committed validation report")
    return f"{same} of {len(cells)} conditions identical, largest accuracy difference {100 * worst:.3f} pp"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, required=True, help="work folder outside the repo")
    p.add_argument("--data-root", required=True)
    p.add_argument("--runs", nargs="+", choices=RUNS, default=RUNS, metavar="RUN")
    p.add_argument("--rehearse", action="store_true", help="validation instead of test; nothing is stored")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--hf-repo", default=hf_runs.REPO_ID)
    p.add_argument("--hf-prefix", default="molab/")
    a = p.parse_args()
    if a.runs_dir.resolve().is_relative_to(REPO):
        p.error("--runs-dir must be outside the repo")
    if not a.rehearse and not design_frozen():
        p.error("the design is not frozen (docs/decisions.md)")
    client = hf_runs.api()
    stored = set()
    if not a.rehearse:
        print(f"[hf] token of {hf_runs.check(client, a.hf_repo)} can write to {a.hf_repo}", flush=True)
        stored = set(hf_runs.retried(lambda: client.list_repo_files(a.hf_repo), f"listing {a.hf_repo}"))
    split = "val" if a.rehearse else "test"
    root = a.runs_dir / split
    failed = []
    for run in a.runs:
        if f"{a.hf_prefix}{run}/eval_test.json" in stored:
            print(f"[skip] {run}: its test result is already stored", flush=True)
            continue
        try:
            folder = fetch(client, run, root, a.hf_repo, a.hf_prefix)
            if a.rehearse or not all((folder / name).is_file() for name in outputs(split)):
                score(folder, split, a.data_root, a.workers)
            report = read_report(folder, split)
            if a.rehearse:
                print(f"[rehearsal] {run}: {check_rehearsal(report, run)}", flush=True)
                continue
            check_test(report, run)
            size = hf_runs.add_files(client, folder, outputs(split), a.hf_repo, a.hf_prefix,
                                     f"{a.hf_prefix}{run}: test evaluation")
            print(f"[push] {run}: 16 conditions scored and stored, {size / 2**20:.1f} MiB", flush=True)
        except Exception as err:  # noqa: BLE001 - the next runs go on; starting again repeats only what is missing
            failed.append(run)
            print(f"[fail] {run}: {type(err).__name__}: {err}", flush=True)
    if failed:
        sys.exit(f"FAILED runs {failed}: see the [fail] lines; start again to repeat only these")
    print(f"[done] {'rehearsal' if a.rehearse else 'test evaluation'} of {len(a.runs)} runs complete", flush=True)


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
