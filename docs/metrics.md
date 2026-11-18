# RG-MFA evaluation metric definitions

## Task and conventions

This is single-label classification with K = 45 classes. Each image has exactly one ground-truth label `y_i` and one Top-1 prediction `ŷ_i = argmax_k logits[i,k]`. If logits are tied, PyTorch selects the first index; use the same tie-breaking rule for every model. Softmax is not needed to compute argmax. Class ID order must remain identical across the dataset, checkpoints, evaluation and paper.

All scores in JSON/API outputs are fractions in [0,1]. CSV/paper columns ending in `_pct` are percentages. Accuracy Drop uses **percentage points (pp)**. For example, a decrease from 90% to 80% is a drop of 10 pp, rather than a relative decrease of 10%.

## Accuracy

For N images, `Accuracy = (1/N) Σ_i 1[ŷ_i = y_i]`.

Higher is better. Accuracy is the fraction of correct predictions over the entire evaluation set; do not average batch accuracies when batch sizes differ. It is easy to interpret but can hide poor performance on difficult or rare classes and does not measure probability calibration.

## Confusion matrix and Macro-F1

`C[a,b]` counts images with true class a predicted as class b. Rows represent ground truth; columns represent predictions. For class k:

```text
TP_k = C[k,k]
FP_k = sum_a C[a,k] - TP_k
FN_k = sum_b C[k,b] - TP_k
Precision_k = TP_k / (TP_k + FP_k)
Recall_k    = TP_k / (TP_k + FN_k)
F1_k        = 2 TP_k / (2 TP_k + FP_k + FN_k)
Macro-F1    = (1/45) sum_(k=0..44) F1_k
support_k   = sum_b C[k,b]
```

If a denominator is zero, the corresponding metric is zero (`zero_division=0`). **Always average over all 45 classes**, including classes absent from a smoke subset. Do not compute `F1(mean precision, mean recall)` or substitute weighted-F1 for Macro-F1. The planned full evaluation split has 140 images per class; if the audit establishes a different split, document it and update the registered protocol before testing.

Higher Macro-F1 is better. Equal class weights make difficult classes more visible than in Accuracy. However, Macro-F1 does not describe which classes are confused, distinguish error severity or measure calibration. Report per-class F1/support and the confusion matrix alongside it.

Hand-calculated example with K=3 to verify the formulas; these are not experimental measurements:

```text
y_true = [0,0,1,1,2,2]
y_pred = [0,0,0,1,1,1]
C = [[2,0,0], [1,1,0], [0,2,0]]
Accuracy = 3/6 = 0.5
F1 = [4/5, 2/5, 0]
Macro-F1 = (4/5 + 2/5 + 0)/3 = 0.4
```

If the same example is evaluated in a 45-class universe, the other 42 classes have F1=0 and Macro-F1 becomes 1.2/45. State the class universe explicitly; do not interpret smoke-subset F1 as real model performance.

## Robustness and the primary metric

**Group repository integration:** `docs/protocol.md` currently proposes **Unseen Mean Accuracy** as the primary endpoint and Overall Mean Corrupted Accuracy as secondary. Preserve the repository's proposal for group review before design freeze; the choice in the earlier Word draft does not automatically override the newer protocol. Select checkpoints using `(clean val Accuracy + mean seen val Accuracy)/2`, as specified in `configs/base.yaml`, without using unseen families.

Each condition is a `(corruption family, severity)` pair. There are 5 families × 3 levels = 15 corrupted conditions; clean images are evaluated separately. Every condition uses **the same image IDs and ground-truth labels**, with identical corruption instances across models and training seeds.

```text
A_corr = (1/15) Σ_(c=1..5) Σ_(s=1..3) A_(c,s)
A_seen = (1/9) Σ_(c in the 3 seen families) Σ_(s=1..3) A_(c,s)
A_unseen = (1/6) Σ_(c in the 2 unseen families) Σ_(s=1..3) A_(c,s)
F1_corr = (1/15) Σ_(c,s) MacroF1_(c,s)
A_worst = min_(c,s) A_(c,s)
Drop_pp = 100 × (A_clean - A_corr)
```

The repository's proposed primary metric is **Unseen Mean Top-1 Accuracy**. Supporting metrics are overall mean corrupted Accuracy, clean Accuracy/Macro-F1, mean corrupted Macro-F1, seen Accuracy, worst-condition Accuracy and Drop_pp. Conditions receive equal weight: Overall = (9×Seen + 6×Unseen)/15, **not** (Seen+Unseen)/2. Corrupted Macro-F1 is the mean of condition-level Macro-F1 values; do not pool predictions from all 15 conditions before computing F1.

`A_worst` is the lowest condition-level Accuracy, not per-image adversarial robustness. `Drop_pp` can be negative if a corruption improves predictions; do not clamp it to zero. A strong average can still hide poor performance at high severity, so report results for every family/severity. This suite is designed by the group; do not describe it as an official RESISC45-C benchmark or ImageNet-C mCE.

The repository evaluator uses `level_idx=0,1,2`, with clean `=-1`; paper levels L1/L2/L3 correspond to idx+1. Family names are `gaussian_noise`, `gaussian_blur`, `jpeg`, `motion_blur` and `haze`, matching the existing YAML.

Before design freeze, the scope is clean + 9 seen conditions. `suite_complete` indicates coverage of the selected scope; only `full_suite_complete` confirms clean plus all seen/unseen conditions. Unseen/overall/worst/drop metrics remain `null` until their required conditions are complete, preventing a partial-condition average from being presented as overall performance. `selection_score` is also `null` if any of the 9 seen conditions are missing. Partial smoke results must not appear in research tables.

## Aggregation across seeds

For R training seeds under the same checkpoint-selection and evaluation protocol:

```text
mean = (1/R) Σ_r m_r
sample_SD = sqrt[Σ_r (m_r - mean)^2 / (R - 1)]
```

Compute condition summaries for **each training seed first**, then calculate the mean ± sample SD of the same metric across seeds. Use `ddof=1`; SD is undefined for one seed (`null`/blank), so do not report `±0`. State n_seeds and the seed IDs. Between-seed SD is not a confidence interval; three runs alone do not establish statistical significance.

The paired bootstrap in `scripts/stats.py` resamples **source image IDs** after averaging the paired correctness differences across the selected conditions and shared seeds. The full test evaluation contains 100,768 image versions from 6,298 source images. The percentile interval measures variation across these source images conditional on the available training seeds.

## Reference alignment

The implementation in `rgmfa/metrics.py` matches [scikit-learn Accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) and [scikit-learn F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), with `labels=range(45), average="macro", zero_division=0`. Public APIs retain the prediction-first order: `accuracy(pred, target)`, `macro_f1(pred, target, num_classes=45)` and `confusion(pred, target)`. The detailed function `classification_metrics(y_true, y_pred, num_classes)` takes ground truth first. The corruption setting is inspired by [Hendrycks & Dietterich](https://arxiv.org/abs/1903.12261); the mean-accuracy definitions here are group protocol choices and do not reuse the mCE definition.
