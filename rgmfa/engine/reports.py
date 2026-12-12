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
# What each comparison tests, with the research question or hypothesis of the paper it answers.
QUESTIONS = {"augmentation": "Augmentation", "consistency": "Consistency loss (RQ4)", "matched_projection": "Projection head (RQ2)",
             "multi_scale": "Multi-scale fusion (RQ2)", "multi_scale_with_projection": "Head and fusion (RQ2)",
             "concat_control": "Concatenation", "learned_gate": "Learned gate (RQ3)", "agreement": "Agreement (RQ3, H3)",
             "full_method": "Full method (RQ5, H1)"}
# Corruption families as the paper writes them.
FAMILY_NAMES = {"gaussian_noise": "Gaussian noise", "gaussian_blur": "Gaussian blur", "jpeg": "JPEG",
                "motion_blur": "motion blur", "haze": "haze"}
# Main-matrix runs: <Model>_seed<N>. Variants of a model (lambda grid, data fraction, ...): <Model>_<variant>_seed<N>,
# e.g. B2_lam12_seed42 or P_frac25_seed42. Variants never enter the main tables, statistics or figures.
RUN_NAME = re.compile(r"(?P<model>[A-Z][0-9a-z]*)(?:_(?P<variant>[a-z][a-z0-9.]*))?_seed(?P<seed>\d+)")


def family_name(family: str, sep: str = " ") -> str:
    """Display name of a corruption family (or 'clean'); sep joins its words, e.g. a newline for tick labels."""
    return FAMILY_NAMES.get(family, family.replace("_", " ")).replace(" ", sep)


def _protocol(report):
    """What two evaluations must share to be compared: class order, corruption suite, split list, image size and
    the evaluated conditions with their sample counts."""
    meta = report["metadata"]
    return (tuple(meta[name]["sha256"] for name in ("classes", "suite", "split_list")),
            tuple(report["class_names"]), meta.get("image_size", 224),
            tuple((c["condition"], c["level_idx"], c["group"], c["n_samples"]) for c in report["conditions"]))


def read_runs(root, split, variants=None):
    """Main-matrix evaluations {(model, seed): report}. Variant runs are skipped; pass a list as `variants`
    to collect them as {run_id, model_id, variant, seed, report}. Collected variants must share the main runs'
    protocol (same suite, split, classes and conditions). Any other directory name is an error."""
    runs, signature, variant_protocols = {}, None, []
    for path in sorted(Path(root).glob(f"*/eval_{split}.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        meta = report["metadata"]
        if meta["data_kind"] == "synthetic_smoke":
            continue
        match = RUN_NAME.fullmatch(path.parent.name)
        if not match or match["model"] not in MODELS:
            raise ValueError(f"{path}: expected <Model>_seed<N> (main matrix) or <Model>_<variant>_seed<N>, "
                             f"Model one of {', '.join(MODELS)}")
        if match["variant"]:
            if variants is not None:
                variant_protocols.append((path, _protocol(report)))
                variants.append(dict(run_id=path.parent.name, model_id=match["model"], variant=match["variant"],
                                     seed=int(match["seed"]), report=report))
            continue
        key = match["model"], int(match["seed"])
        if (key in runs or meta.get("run_id") != path.parent.name or
            meta.get("model_id") not in (None, key[0]) or meta.get("training_seed") not in (None, key[1])):
            raise ValueError(f"{path}: inconsistent model or seed identity")
        if (meta["data_kind"] != "real" or meta["split"] != split or not report["suite_complete"]
            or not meta.get("image_coverage_checked") or not meta.get("split_list_canonical")):
            raise ValueError(f"{path}: need a complete real run on the canonical split")
        if split == "test" and not (report["full_suite_complete"] and meta.get("design_frozen") and report["suite_fingerprint"]):
            raise ValueError(f"{path}: final test needs the frozen full suite")
        if split == "test" and not (meta.get("checkpoint_inference") and meta.get("checkpoint_sha256")):
            raise ValueError(f"{path}: final test results must come from the hashed checkpoint "
                             "(scripts/evaluate.py --checkpoint), not from a predictions CSV")
        protocol = _protocol(report)
        if signature is not None and protocol != signature:
            raise ValueError(f"{path}: class order, split, size or corruption suite differs")
        signature = protocol
        runs[key] = report
    if not runs:
        raise ValueError(f"No eligible real {split} evaluations in {root}")
    for path, protocol in variant_protocols:
        if protocol != signature:
            raise ValueError(f"{path}: variant run differs from the main runs in class order, split, size or "
                             "corruption suite; re-evaluate it under the current suite")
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
