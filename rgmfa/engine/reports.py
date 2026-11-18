"""Read comparable evaluator artifacts for tables, paired statistics and plots."""
import csv
import json
from pathlib import Path
import re

import numpy as np

from rgmfa.engine.evaluator import file_sha256

MODELS = ("B0", "B1", "B2", "A0", "A1", "A1c", "A2", "P", "X")
PAIRS = (("B0", "B1", "augmentation"), ("B1", "B2", "consistency"),
         ("B2", "A0", "matched_projection"), ("A0", "A1", "multi_scale"),
         ("B2", "A1", "multi_scale_with_projection"), ("A1", "A1c", "concat_control"),
         ("A1", "A2", "learned_gate"), ("A2", "P", "agreement"), ("B2", "P", "full_method"))


def read_runs(root, split):
    runs, signature = {}, None
    for path in sorted(Path(root).glob(f"*/eval_{split}.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        meta = report["metadata"]
        if meta["data_kind"] == "synthetic_smoke":
            continue
        match = re.fullmatch(r"([A-Z][0-9a-z]*)_seed(\d+)", path.parent.name)
        if not match or match[1] not in MODELS:
            raise ValueError(f"{path}: expected a model_seedNN run directory from the experiment index")
        key = match[1], int(match[2])
        if (key in runs or meta.get("run_id") != path.parent.name or
            meta.get("model_id") not in (None, key[0]) or meta.get("training_seed") not in (None, key[1])):
            raise ValueError(f"{path}: inconsistent model or seed identity")
        if (meta["data_kind"] != "real" or meta["split"] != split or not report["suite_complete"]
            or not meta.get("image_coverage_checked") or not meta.get("split_list_canonical")):
            raise ValueError(f"{path}: need a complete real run on the canonical split")
        if split == "test" and not (report["full_suite_complete"] and meta.get("design_frozen") and report["suite_fingerprint"]):
            raise ValueError(f"{path}: final test needs the frozen full suite")
        protocol = (tuple(meta[name]["sha256"] for name in ("classes", "suite", "split_list")),
                    tuple(report["class_names"]), meta.get("image_size", 224),
                    tuple((c["condition"], c["level_idx"], c["group"], c["n_samples"]) for c in report["conditions"]))
        if signature is not None and protocol != signature:
            raise ValueError(f"{path}: class order, split, size or corruption suite differs")
        signature = protocol
        runs[key] = report
    if not runs:
        raise ValueError(f"No eligible real {split} evaluations in {root}")
    return runs


def predictions(root, split, key, report):
    path = Path(root) / f"{key[0]}_seed{key[1]}" / f"predictions_{split}.npz"
    digest = report.get("paired_predictions_sha256")
    if digest and file_sha256(path) != digest:
        raise ValueError(f"{path}: prediction digest differs from its evaluation report")
    with np.load(path, allow_pickle=False) as saved:
        arrays = dict(saved)
    cells = report["conditions"]
    ids, targets = arrays["image_ids"], arrays["targets"]
    if (ids.ndim != 1 or len(set(ids)) != len(ids) or not np.array_equal(ids, np.sort(ids))
        or list(arrays["class_names"]) != report["class_names"]
        or list(arrays["conditions"]) != [c["condition"] for c in cells]
        or list(arrays["level_indices"]) != [c["level_idx"] for c in cells]
        or targets.shape != ids.shape or arrays["predictions"].shape != (len(cells), len(ids))
        or any(c["n_samples"] != len(ids) for c in cells)):
        raise ValueError(f"{path}: IDs or prediction axes do not align with the evaluation")
    return arrays


def aligned(a, b):
    for field in ("image_ids", "targets", "conditions", "level_indices", "class_names"):
        if not np.array_equal(a[field], b[field]):
            raise ValueError(f"Paired predictions do not align on {field}")


def common_seeds(runs, a, b):
    return sorted({seed for model, seed in runs if model == a and (b, seed) in runs})


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
