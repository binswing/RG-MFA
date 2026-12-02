"""Compare two evaluations of the same checkpoints, e.g. a re-evaluation on another machine against the original.

    python scripts/compare_evaluations.py --runs-dir runs/tv4_phase3_cpu --reference runs --out comparison.csv

Every main-matrix run in --runs-dir is compared with the run of the same name in --reference. Both evaluations must
have scored the same checkpoint (checkpoint_sha256) under the same protocol: suite, split list, class order and
conditions. The CSV gives the clean and seen accuracy differences in pp and, when both runs keep their
predictions_<split>.npz, how many of the paired predictions differ.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.reports import aligned, predictions, read_runs, write_csv

FIELDS = ("run_id", "clean_delta_pp", "seen_delta_pp", "different_predictions", "total_predictions")


def _protocol(report):
    meta = report["metadata"]
    return ([meta[name]["sha256"] for name in ("suite", "split_list", "classes")], report["class_names"],
            [(c["condition"], c["level_idx"], c["n_samples"]) for c in report["conditions"]])


def compare(runs_dir, reference, split="val"):
    """One row per run of `runs_dir`: this evaluation minus the reference evaluation of the same checkpoint."""
    runs_dir, reference = Path(runs_dir), Path(reference)
    evaluated, original = read_runs(runs_dir, split), read_runs(reference, split)
    rows = []
    for key, report in sorted(evaluated.items()):
        run_id = f"{key[0]}_seed{key[1]}"
        baseline = original.get(key)
        if baseline is None:
            raise ValueError(f"{run_id}: no {split} evaluation in {reference}")
        checkpoint = report["metadata"].get("checkpoint_sha256")
        if not checkpoint or checkpoint != baseline["metadata"].get("checkpoint_sha256"):
            raise ValueError(f"{run_id}: the two evaluations did not score the same hashed checkpoint")
        if _protocol(report) != _protocol(baseline):
            raise ValueError(f"{run_id}: the two evaluations differ in suite, split list, class order or conditions")
        summary, base = report["summary"], baseline["summary"]
        row = dict(run_id=run_id, clean_delta_pp=100 * (summary["clean_accuracy"] - base["clean_accuracy"]),
                   seen_delta_pp=100 * (summary["seen_accuracy"] - base["seen_accuracy"]),
                   different_predictions=None, total_predictions=None)
        npz = Path(run_id) / f"predictions_{split}.npz"
        if (runs_dir / npz).is_file() and (reference / npz).is_file():
            left, right = predictions(runs_dir, split, key, report), predictions(reference, split, key, baseline)
            aligned(left, right)
            row.update(different_predictions=int((left["predictions"] != right["predictions"]).sum()),
                       total_predictions=int(left["predictions"].size))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs-dir", type=Path, required=True, help="the evaluations to check")
    parser.add_argument("--reference", type=Path, default=Path("runs"), help="the evaluations to compare against")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--out", type=Path, required=True, help="CSV file to create (must not exist)")
    args = parser.parse_args()
    try:
        rows = compare(args.runs_dir, args.reference, args.split)
        write_csv(args.out, rows, FIELDS)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for row in rows:
        counted = (f"{row['different_predictions']} of {row['total_predictions']} predictions differ"
                   if row["total_predictions"] else "no paired predictions")
        print(f"{row['run_id']}: clean {row['clean_delta_pp']:+.4f} pp, seen {row['seen_delta_pp']:+.4f} pp, {counted}")


if __name__ == "__main__":
    main()
