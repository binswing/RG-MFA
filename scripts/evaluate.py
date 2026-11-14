"""Phase-1 evaluation of exported predictions -> eval_<split>.json + paired predictions.

--split test only works after the design-freeze entry exists in docs/decisions.md.

Owner: TV4.  Usage:
    python scripts/evaluate.py --run runs/P_seed42 --split val
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmfa.engine.evaluator import evaluate


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--checkpoint", default="best.pt", help="CSV provenance only; weights are not loaded")
    p.add_argument("--predictions", help="CSV; default: <run>/predictions_<split>.csv")
    p.add_argument("--classes", default=None, help="Ordered classes.txt (45 labels)")
    p.add_argument("--manifest", default=None,
                   help="split list to check every image against; real data defaults to data/splits/<split>.txt")
    p.add_argument("--suite", default=None)
    p.add_argument("--include-unseen", action="store_true", help="Post-freeze only")
    p.add_argument("--allow-partial", action="store_true", help="Validation smoke only")
    p.add_argument("--data-kind", choices=["real", "synthetic_smoke"], default="real")
    a = p.parse_args()
    try:
        result = evaluate(a.run, a.split, a.suite, checkpoint=a.checkpoint,
                          predictions_path=a.predictions, classes_path=a.classes, manifest_path=a.manifest,
                          include_unseen=a.include_unseen, allow_partial=a.allow_partial, data_kind=a.data_kind)
    except (ValueError, OSError, KeyError, TypeError) as error:
        p.error(str(error))
    print(f"Saved {a.run}/eval_{a.split}.json; scope={result['scope']}; complete={result['suite_complete']}")


if __name__ == "__main__":  # required on Windows (DataLoader workers use spawn)
    main()
