"""Single-label Top-1 metrics. All scores are fractions except *_pp fields.

The fixed class universe is intentional: classes absent from a small smoke
sample still contribute zero to Macro-F1 (equivalent to sklearn labels=range(K),
average='macro', zero_division=0). Confusion rows=true, columns=predicted.
"""
from numbers import Integral

import numpy as np


def accuracy(pred, target) -> float:
    """Repository API: predictions first; return a fraction."""
    p, y = np.asarray(pred), np.asarray(target)
    for values in (p, y):
        if values.ndim != 1 or not values.size or values.dtype.kind not in "iu" or np.any(values < 0):
            raise ValueError("Expected nonempty one-dimensional nonnegative integer labels")
    if p.shape != y.shape:
        raise ValueError("Predictions and targets must have equal lengths")
    return float(np.mean(p == y))


def macro_f1(pred, target, num_classes: int = 45) -> float:
    return classification_metrics(target, pred, num_classes)["macro_f1"]


def confusion(pred, target, num_classes: int = 45):
    """True classes on rows, predictions on columns."""
    return np.asarray(classification_metrics(target, pred, num_classes)["confusion_matrix"])


def mean_over_conditions(acc: dict, families: tuple[str, ...]) -> float:
    """Mean available cells; the evaluator checks complete suite coverage."""
    if not families or len(set(families)) != len(families):
        raise ValueError("Requested families must be nonempty and unique")
    if any(not any(key[0] == family for key in acc) for family in families):
        raise ValueError("A requested family is missing")
    scores = [value for key, value in acc.items() if key[0] in families]
    if any(not np.isfinite(value) or not 0 <= value <= 1 for value in scores):
        raise ValueError("Accuracy values must be finite fractions in [0,1]")
    return float(np.mean(scores))


def worst_condition(acc: dict) -> tuple[tuple, float]:
    if not acc or any(not np.isfinite(value) or not 0 <= value <= 1 for value in acc.values()):
        raise ValueError("Expected nonempty condition accuracies in [0,1]")
    key = min(acc, key=acc.get)
    return key, float(acc[key])


def classification_metrics(y_true, y_pred, num_classes=45):
    """Compute dataset-level metrics, never an average of batch F1 scores."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, Integral) or num_classes < 1:
        raise ValueError("num_classes must be a positive integer")
    truth, pred = np.asarray(y_true), np.asarray(y_pred)
    for name, values in (("y_true", truth), ("y_pred", pred)):
        if values.ndim != 1 or not values.size:
            raise ValueError(f"{name} must be a nonempty one-dimensional sequence")
        if values.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integer class IDs, not floats or booleans")
        if np.any(values < 0) or np.any(values >= num_classes):
            raise ValueError(f"{name} contains an ID outside [0, {num_classes - 1}]")
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have equal lengths")
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (truth, pred), 1)
    tp = confusion.diagonal()
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros(num_classes), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros(num_classes), where=support != 0)
    denominator = support + predicted  # 2 TP + FP + FN
    f1 = np.divide(2 * tp, denominator, out=np.zeros(num_classes), where=denominator != 0)
    return {
        "n_samples": int(truth.size),
        "accuracy": float(tp.sum() / truth.size),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": confusion.tolist(),
        "per_class": [
            {"class_id": i, "precision": float(precision[i]), "recall": float(recall[i]),
             "f1": float(f1[i]), "support": int(support[i]),
             "predicted_count": int(predicted[i])}
            for i in range(num_classes)
        ],
    }


def summarize_seeds(values):
    """Sample SD (ddof=1); one seed has no estimable between-run SD."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty sequence of finite seed scores")
    return {"n_seeds": int(values.size), "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if values.size > 1 else None}
