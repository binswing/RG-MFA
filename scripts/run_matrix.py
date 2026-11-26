"""Run configs x seeds (train + val eval); skips runs whose best.pt and eval_val.json exist.

Each run is `scripts/train.py` (resumes from last.pt when interrupted) followed by
`scripts/evaluate.py --checkpoint best.pt --split val`, in separate processes. Configs are named by
their `name:` field (B0, B1, B2, A0, A1, A1c, A2, P, X).

Owner: TV3.  Usage:
    python scripts/run_matrix.py --configs B0 B1 B2 A0 A1 A2 P --seeds 42
    python scripts/run_matrix.py --configs B2 A2 P --seeds 123 2026 --set data.num_workers=2
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def experiment_configs() -> dict[str, Path]:
    """{config name: path} for configs/experiments/*.yaml."""
    out = {}
    for path in sorted((REPO / "configs/experiments").glob("*.yaml")):
        name = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("name")
        if name:
            out[name] = path
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    a = p.parse_args()
    known = experiment_configs()
    unknown = [c for c in a.configs if c not in known]
    if unknown:
        p.error(f"unknown configs {unknown}; known: {sorted(known)}")

    python = sys.executable
    for name in a.configs:
        for seed in a.seeds:
            run = Path(a.runs_dir) / f"{name}_seed{seed}"
            if (run / "best.pt").is_file() and (run / "eval_val.json").is_file():
                print(f"[skip] {run}: trained and evaluated")
                continue
            commands = [
                [python, str(REPO / "scripts/train.py"), "--config", str(known[name]), "--seed", str(seed),
                 "--runs-dir", a.runs_dir] + (["--set", *a.set] if a.set else []),
                [python, str(REPO / "scripts/evaluate.py"), "--run", str(run), "--checkpoint", "best.pt",
                 "--split", "val"],
            ]
            for command in commands:
                print("[run] " + " ".join(command), flush=True)
                if not a.dry_run:
                    subprocess.run(command, check=True)


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
