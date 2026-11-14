import numpy as np
import pytest

from rgmfa.metrics import accuracy, macro_f1, mean_over_conditions, worst_condition


def test_accuracy_and_macro_f1_perfect():
    y = np.arange(45).repeat(2)
    assert accuracy(y, y) == pytest.approx(1.0)
    assert macro_f1(y, y) == pytest.approx(1.0)


def test_macro_f1_is_unweighted_over_classes():
    y = np.array([0, 0, 0, 1])
    p = np.array([0, 0, 0, 0])            # class 1 never predicted -> F1_1 = 0
    assert macro_f1(p, y, num_classes=2) == pytest.approx((6 / 7 + 0) / 2)


def test_mean_over_conditions_weights_each_condition_equally():
    acc = {("gaussian_noise", 0): 0.9, ("gaussian_noise", 1): 0.7, ("haze", 0): 0.5}
    assert mean_over_conditions(acc, ("gaussian_noise",)) == pytest.approx(0.8)
    assert mean_over_conditions(acc, ("gaussian_noise", "haze")) == pytest.approx(0.7)
    assert worst_condition(acc) == (("haze", 0), 0.5)
