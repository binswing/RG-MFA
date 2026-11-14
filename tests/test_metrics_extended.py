"""Hand-calculated checks for the public evaluation contract."""
import unittest

import numpy as np

from rgmfa.metrics import classification_metrics, summarize_seeds


class MetricTests(unittest.TestCase):
    def test_confusion_and_macro_f1_are_classwise_not_micro(self):
        # Per-class F1 = [4/5, 2/5, 0]; micro-F1 would incorrectly give 0.5.
        result = classification_metrics([0, 0, 1, 1, 2, 2], [0, 0, 0, 1, 1, 1], 3)
        self.assertEqual(result["confusion_matrix"], [[2, 0, 0], [1, 1, 0], [0, 2, 0]])
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], .4)
        self.assertAlmostEqual(result["per_class"][0]["precision"], 2 / 3)
        self.assertEqual(result["per_class"][2]["recall"], 0)
        self.assertEqual(result["n_samples"], 6)

    def test_absent_classes_still_count_in_fixed_label_universe(self):
        result = classification_metrics([0, 0], [0, 0], 45)
        self.assertEqual(result["accuracy"], 1)
        self.assertAlmostEqual(result["macro_f1"], 1 / 45)
        self.assertEqual(len(result["per_class"]), 45)
        self.assertEqual(result["per_class"][44]["support"], 0)

    def test_perfect_and_completely_wrong(self):
        self.assertEqual(classification_metrics([0, 1], [0, 1], 2)["macro_f1"], 1)
        self.assertEqual(classification_metrics([0, 1], [1, 0], 2)["macro_f1"], 0)

    def test_invalid_inputs_do_not_silently_cast_or_truncate(self):
        cases = [([], [], 3), ([0], [0, 1], 3), ([0.5], [0], 3),
                 ([0], [3], 3), ([-1], [0], 3), ([[0]], [0], 3),
                 ([True], [0], 3), ([0], [0], 0), ([0], [0], 2.0)]
        for truth, pred, classes in cases:
            with self.subTest(truth=truth, pred=pred, classes=classes):
                with self.assertRaises(ValueError):
                    classification_metrics(truth, pred, classes)

    def test_matches_reference_on_imbalanced_predictions(self):
        from sklearn.metrics import accuracy_score, f1_score
        rng = np.random.default_rng(2026)
        truth = rng.integers(0, 7, 231)
        pred = rng.integers(0, 5, 231)
        result = classification_metrics(truth, pred, 9)
        self.assertAlmostEqual(result["accuracy"], accuracy_score(truth, pred))
        self.assertAlmostEqual(result["macro_f1"], f1_score(
            truth, pred, labels=list(range(9)), average="macro", zero_division=0))

    def test_seed_sd_is_sample_sd_and_single_seed_is_undefined(self):
        result = summarize_seeds([.7, .8, .9])
        self.assertAlmostEqual(result["mean"], .8)
        self.assertAlmostEqual(result["sample_sd"], .1)
        self.assertIsNone(summarize_seeds([.8])["sample_sd"])
        for values in [[], [float("nan")]]:
            with self.assertRaises(ValueError):
                summarize_seeds(values)


if __name__ == "__main__":
    unittest.main()
