"""TV4 phase 1: paired predictions and a PyTorch model/dataloader boundary.

Level indices: corruptions 0,1,2; clean=-1. JSON scores are fractions;
CSV *_pct fields are percent, *_pp fields are percentage points.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from numbers import Integral
from pathlib import Path
import platform
import re
import shutil
import subprocess

import numpy as np
import yaml

from rgmfa.metrics import classification_metrics


REPO = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO / "data" / "splits"  # TV2's committed classes.txt and <split>.txt lists
FIELDS = ("image_id", "y_true", "y_pred", "condition", "level_idx")


def load_suite(path):
    suite = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(suite, dict) or not isinstance(suite.get("families"), dict) or not suite["families"]:
        raise ValueError("Suite needs a nonempty families mapping")
    for family, spec in suite["families"].items():
        if family == "clean" or not isinstance(family, str) or not family.strip():
            raise ValueError("Corruption names must be nonblank and exclude clean")
        if spec.get("group") not in ("seen", "unseen") or len(spec.get("levels", [])) != 3:
            raise ValueError("Each family needs a seen/unseen group and three severity levels")
    if {spec["group"] for spec in suite["families"].values()} != {"seen", "unseen"}:
        raise ValueError("Suite needs both seen and unseen families")
    return suite


def design_frozen(path=REPO / "docs/decisions.md"):
    """Only actual decisions count; commented examples never unlock test."""
    text = re.sub(r"<!--.*?-->", "", Path(path).read_text(encoding="utf-8"), flags=re.S)
    for line in text.splitlines():
        if line.strip().startswith("DESIGN FREEZE:"):
            return True
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", cells[0]) and cells[1].startswith("DESIGN FREEZE:"):
            return True
    return False


def _integer(value):
    if isinstance(value, bool):
        raise ValueError("Labels and level indices must be integers, not booleans")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    raise ValueError(f"Expected integer class/level ID, received {value!r}")


def evaluate_predictions(rows, suite, class_names, *, include_unseen=False, allow_partial=False, manifest=None):
    """Validate paired IDs, fixed classes and complete coverage of the selected scope.

    Pre-freeze scope is clean + seen. Overall corrupted metrics are undefined
    until all seen/unseen conditions are present. evaluate() enforces freeze rules;
    this low-level measurement API has no dataset or protocol-state side effects.
    """
    if (not class_names or len(set(class_names)) != len(class_names) or
            any(not isinstance(name, str) or not name.strip() for name in class_names)):
        raise ValueError("Need unique nonblank class names in checkpoint ID order")
    all_conditions = [("clean", -1)] + [
        (family, level) for family, spec in suite["families"].items() for level in range(len(spec["levels"]))]
    expected = [key for key in all_conditions if key[0] == "clean" or include_unseen or
                suite["families"][key[0]]["group"] == "seen"]
    groups = defaultdict(dict)
    for index, row in enumerate(rows, start=2):
        if any(field not in row for field in FIELDS):
            raise ValueError(f"Row {index}: required columns are {FIELDS}")
        image_id = row["image_id"]
        if not isinstance(image_id, str) or not image_id.strip() or image_id != image_id.strip():
            raise ValueError(f"Row {index}: invalid image_id")
        key = (row["condition"], _integer(row["level_idx"]))
        if key not in expected:
            raise ValueError(f"Unexpected condition {key}; unseen rows require the post-freeze scope")
        if image_id in groups[key]:
            raise ValueError(f"Duplicate image ID {image_id} in {key}")
        groups[key][image_id] = (_integer(row["y_true"]), _integer(row["y_pred"]))
    if ("clean", -1) not in groups:
        raise ValueError("Clean predictions with level_idx=-1 are required")
    missing = [f"{c}:{level}" for c, level in expected if (c, level) not in groups]
    if missing and not allow_partial:
        raise ValueError(f"Incomplete scope: {missing}; partial is for validation smoke only")
    clean_labels = {i: pair[0] for i, pair in groups[("clean", -1)].items()}
    if manifest is not None and clean_labels != manifest:
        raise ValueError("Prediction IDs/labels do not match the split manifest")
    conditions = []
    for family, level in expected:
        if (family, level) not in groups:
            continue
        group = groups[(family, level)]
        if {i: pair[0] for i, pair in group.items()} != clean_labels:
            raise ValueError(f"Mismatched IDs or ground-truth labels in {family}:{level}")
        truth, prediction = zip(*group.values())
        conditions.append({"condition": family, "level_idx": level,
                           "group": "clean" if family == "clean" else suite["families"][family]["group"],
                           **classification_metrics(truth, prediction, len(class_names))})
    clean, corrupted = conditions[0], conditions[1:]
    seen = [item for item in corrupted if item["group"] == "seen"]
    unseen = [item for item in corrupted if item["group"] == "unseen"]
    full = len(conditions) == len(all_conditions)

    def mean(items, key):
        return float(np.mean([item[key] for item in items])) if items else None

    seen_complete = len(seen) == sum(len(s["levels"]) for s in suite["families"].values() if s["group"] == "seen")
    unseen_complete = len(unseen) == sum(len(s["levels"]) for s in suite["families"].values() if s["group"] == "unseen")
    overall = mean(corrupted, "accuracy") if full else None
    summary = {
        "clean_accuracy": clean["accuracy"], "clean_macro_f1": clean["macro_f1"],
        "seen_accuracy": mean(seen, "accuracy") if seen_complete else None,
        "unseen_accuracy": mean(unseen, "accuracy") if unseen_complete else None,
        "mean_corrupted_accuracy": overall,
        "mean_corrupted_macro_f1": mean(corrupted, "macro_f1") if full else None,
        "worst_condition_accuracy": min((item["accuracy"] for item in corrupted), default=None) if full else None,
        "accuracy_drop_pp": 100 * (clean["accuracy"] - overall) if overall is not None else None,
        "selection_score": .5 * (clean["accuracy"] + mean(seen, "accuracy")) if seen_complete else None,
    }
    return {"schema_version": 1, "suite_complete": not missing, "full_suite_complete": full,
            "scope": "all" if include_unseen else "clean_and_seen", "missing_conditions": missing,
            "suite_version": suite.get("version"), "suite_fingerprint": suite.get("fingerprint"),
            "class_names": class_names, "summary": summary, "conditions": conditions}


def evaluate_model(model, loaders, *, num_classes=45, device="cpu"):
    """TV2 supplies {(family, zero-based level): loaders}; TV3 loads the model.

    Batch: image/label/image_id. Output: logits tensor or dict(logits, gates?,
    agreement?). Caller places model on device. No checkpoint selection here.
    """
    import torch

    rows = []
    previous_modes = {module: module.training for module in model.modules()}
    model.eval()
    try:
        with torch.inference_mode():
            for (condition, level), loader in loaders.items():
                for batch in loader:
                    images, labels, ids = batch["image"].to(device), batch["label"], batch["image_id"]
                    if labels.ndim != 1 or labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
                        raise ValueError("Labels must be a one-dimensional integer tensor")
                    if len(ids) != len(labels) or images.shape[0] != len(labels):
                        raise ValueError("Mismatched batch sizes")
                    if torch.any(labels < 0) or torch.any(labels >= num_classes):
                        raise ValueError("Label ID outside the class universe")
                    output = model(images)
                    logits = output["logits"] if isinstance(output, dict) else output
                    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (len(labels), num_classes):
                        raise ValueError(f"Expected logits [B,{num_classes}]")
                    if not torch.isfinite(logits).all():
                        raise ValueError("Nonfinite logits")
                    extras = {}
                    for name in ("gates", "agreement"):
                        value = output.get(name) if isinstance(output, dict) else None
                        if value is not None:
                            if tuple(value.shape) != (len(labels), 3) or not torch.isfinite(value).all():
                                raise ValueError(f"Expected finite {name} [B,3]")
                            extras[name] = value.cpu().tolist()
                    for i, (image_id, truth, pred) in enumerate(zip(ids, labels.cpu().tolist(), logits.argmax(1).cpu().tolist())):
                        if not isinstance(image_id, str) or not image_id.strip():
                            raise ValueError("image_id must contain stable strings")
                        rows.append(dict(image_id=image_id, y_true=truth, y_pred=pred,
                                         condition=condition, level_idx=level,
                                         **{name: values[i] for name, values in extras.items()}))
    finally:
        for module, training in previous_modes.items():
            module.training = training
    return rows


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_reports(report, rows, run_dir, split, metadata):
    """Keep the repo's eval_<split>.json and paired predictions_<split>.npz."""
    out = Path(run_dir)
    paths = [out / f"eval_{split}.json", out / f"eval_{split}_conditions.csv",
             out / f"eval_{split}_per_class.csv", out / f"predictions_{split}.npz"]
    if any(path.exists() for path in paths):
        raise FileExistsError("Evaluation artifacts already exist; use a new run/output directory")
    out.mkdir(parents=True, exist_ok=True)
    payload = {**report, "metadata": metadata,
               "units": {"json_scores": "fraction", "csv_scores": "percent", "accuracy_drop_pp": "percentage points"},
               "confusion_orientation": "rows=true, columns=predicted"}
    keys = [(item["condition"], item["level_idx"]) for item in report["conditions"]]
    ids = sorted(row["image_id"] for row in rows if row["condition"] == "clean")
    by_key = {(row["condition"], _integer(row["level_idx"]), row["image_id"]): row for row in rows}
    arrays = {"image_ids": np.asarray(ids), "conditions": np.asarray([k[0] for k in keys]),
              "level_indices": np.asarray([k[1] for k in keys]), "class_names": np.asarray(report["class_names"]),
              "targets": np.asarray([_integer(by_key[("clean", -1, i)]["y_true"]) for i in ids]),
              "predictions": np.asarray([[_integer(by_key[(family, level, i)]["y_pred"]) for i in ids]
                                         for family, level in keys])}
    for extra in ("gates", "agreement"):
        if any(extra in row for row in rows):
            if not all(extra in row for row in rows):
                raise ValueError(f"Inconsistent {extra} availability across conditions")
            values = np.asarray([[by_key[(family, level, i)][extra] for i in ids] for family, level in keys])
            if values.shape != (len(keys), len(ids), 3) or not np.isfinite(values).all():
                raise ValueError(f"Invalid saved {extra}")
            arrays[extra] = values
    condition_rows, class_rows = [], []
    for item in report["conditions"]:
        key = {"condition": item["condition"], "level_idx": item["level_idx"], "group": item["group"]}
        condition_rows.append({**key, "n_samples": item["n_samples"],
                               "accuracy_pct": 100 * item["accuracy"], "macro_f1_pct": 100 * item["macro_f1"]})
        for cls in item["per_class"]:
            class_rows.append({**key, "class_id": cls["class_id"], "class_name": report["class_names"][cls["class_id"]],
                               "support": cls["support"],
                               **{name + "_pct": 100 * cls[name] for name in ("precision", "recall", "f1")}})
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    paths[0].write_text(serialized + "\n", encoding="utf-8")
    _write_csv(paths[1], condition_rows)
    _write_csv(paths[2], class_rows)
    np.savez_compressed(paths[3], **arrays)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path) -> str:
    """Path as written into reports: repo-relative POSIX inside the repo, otherwise only the file name.
    Reports are committed, so absolute paths would leak user names and differ between machines;
    the sha256 stored next to each path identifies the file content."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO).as_posix()
    except ValueError:
        return resolved.name


def read_split(path, class_names):
    """TV2 split format: class/image.jpg ID per line, labels from classes.txt."""
    labels = {}
    mapping = {name: index for index, name in enumerate(class_names)}
    for image_id in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if not image_id.strip():
            continue
        if image_id != image_id.strip() or image_id in labels or image_id.split("/")[0] not in mapping:
            raise ValueError("Invalid, duplicate or unknown-class ID in split list")
        labels[image_id] = mapping[image_id.split("/")[0]]
    if not labels:
        raise ValueError("Empty split list")
    return labels


def evaluate(run_dir: str, split: str = "val", suite_path: str | None = None, *,
             checkpoint="best.pt", predictions_path=None, classes_path=None, manifest_path=None,
             include_unseen=False, allow_partial=False, data_kind="real", decisions_path=None) -> dict:
    """Score CSV predictions. Model inference is available through evaluate_model.

    Checkpoint argument records provenance if present; this CSV path never loads
    weights. Dataset/model assembly awaits TV2/TV3's implementations.

    Real data is always checked image by image against a split list (default
    data/splits/<split>.txt), so a run that skipped images cannot be scored as
    complete or produce a selection score. Synthetic smoke data is checked only
    when a manifest is passed explicitly.
    """
    if split not in ("val", "test") or data_kind not in ("real", "synthetic_smoke"):
        raise ValueError("Invalid split or data kind")
    frozen = design_frozen(decisions_path or REPO / "docs/decisions.md")
    if (split == "test" or include_unseen) and not frozen:
        raise ValueError("A real DESIGN FREEZE: decision is required before test or unseen evaluation")
    if split == "test" and (allow_partial or data_kind != "real"):
        raise ValueError("Final test requires real predictions and a complete suite")
    include_unseen = include_unseen or split == "test"
    run = Path(run_dir)
    suite_path = Path(suite_path or REPO / "configs/corruptions/eval_suite.yaml")
    classes_path = Path(classes_path or SPLITS_DIR / "classes.txt")
    predictions_path = Path(predictions_path or run / f"predictions_{split}.csv")
    if not predictions_path.is_file():
        raise ValueError("Phase-1 evaluator needs --predictions CSV. TV2/TV3 checkpoint/data assembly is pending; use evaluate_model with supplied model/loaders.")
    suite = load_suite(suite_path)
    class_names = classes_path.read_text(encoding="utf-8-sig").splitlines()
    if len(class_names) != 45:
        raise ValueError("RESISC45 evaluation needs exactly 45 class names in checkpoint order")
    if split == "test" and not suite.get("fingerprint"):
        raise ValueError("Final test needs the reviewed corruption suite fingerprint")
    canonical_manifest = SPLITS_DIR / f"{split}.txt"
    if manifest_path is None and data_kind == "real":
        if not canonical_manifest.is_file():
            raise ValueError(f"Real {split} evaluation needs the split list {_portable_path(canonical_manifest)} "
                             "(TV2) or --manifest, so that every image is checked as scored")
        manifest_path = canonical_manifest
    manifest = read_split(manifest_path, class_names) if manifest_path else None
    with predictions_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    report = evaluate_predictions(rows, suite, class_names, include_unseen=include_unseen,
                                  allow_partial=allow_partial, manifest=manifest)
    checkpoint_path = run / checkpoint
    metadata = {"created_utc": datetime.now(timezone.utc).isoformat(), "split": split,
                "data_kind": data_kind, "run_id": run.name, "design_frozen": frozen,
                "checkpoint_inference": False,
                "checkpoint_sha256": file_sha256(checkpoint_path) if checkpoint_path.is_file() else None,
                "image_coverage_checked": manifest is not None,
                "split_list_canonical": (manifest_path is not None and
                                         Path(manifest_path).resolve() == canonical_manifest.resolve())}
    metadata["python"] = platform.python_version()
    metadata["packages"] = {}
    for package in ("numpy", "torch", "torchvision", "scikit-learn", "PyYAML"):
        try:
            metadata["packages"][package] = version(package)
        except PackageNotFoundError:
            metadata["packages"][package] = None
    metadata["code_commit"] = None
    if shutil.which("git"):
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True)
        metadata["code_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
        status = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True)
        metadata["code_dirty"] = bool(status.stdout.strip()) if status.returncode == 0 else None
    for name, path in (("predictions", predictions_path), ("suite", suite_path),
                       ("classes", classes_path), ("split_list", manifest_path)):
        metadata[name] = {"path": _portable_path(path), "sha256": file_sha256(path)} if path else None
    for name in ("config.yaml", "meta.json"):
        path = run / name
        metadata[name] = {"path": _portable_path(path), "sha256": file_sha256(path)} if path.is_file() else None
    write_reports(report, rows, run, split, metadata)
    return report
