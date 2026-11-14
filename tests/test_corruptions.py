"""Checklist 13.1: corruptions keep the label, stay in range, and are deterministic per key."""
import numpy as np
import pytest

from rgmfa.data import corruptions as C

LEVELS = {"gaussian_noise": 0.07, "gaussian_blur": 1.6, "jpeg": 50, "motion_blur": 9, "haze": 0.25}
FAMILIES = C.SEEN + C.UNSEEN


def test_rng_for_is_stable():
    a = C.rng_for("airport/airport_001.jpg", "gaussian_noise", 0.07, 2026).integers(0, 2**31, 4)
    b = C.rng_for("airport/airport_001.jpg", "gaussian_noise", 0.07, 2026).integers(0, 2**31, 4)
    c = C.rng_for("airport/airport_002.jpg", "gaussian_noise", 0.07, 2026).integers(0, 2**31, 4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("family", FAMILIES)
def test_shape_dtype_and_change(family, img):
    out = C.apply(img, family, LEVELS[family], image_id="x", seed=0)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - img.astype(int)).mean() > 0.5, "corruption had no visible effect"


@pytest.mark.parametrize("family", FAMILIES)
def test_same_key_same_output(family, img):
    a = C.apply(img, family, LEVELS[family], image_id="x", seed=0)
    b = C.apply(img, family, LEVELS[family], image_id="x", seed=0)
    assert np.array_equal(a, b)


def test_input_not_modified_in_place(img):
    before = img.copy()
    for f in FAMILIES:
        C.apply(img, f, LEVELS[f], image_id="x", seed=0)
    assert np.array_equal(img, before)


@pytest.mark.parametrize("family", ["gaussian_noise", "gaussian_blur", "jpeg", "haze"])
def test_severity_is_monotonic(family, img):
    levels = {"gaussian_noise": [0.03, 0.12], "gaussian_blur": [0.8, 2.4], "jpeg": [80, 20], "haze": [0.1, 0.4]}[family]
    d = [np.abs(C.apply(img, family, lv, "x", 0).astype(int) - img.astype(int)).mean() for lv in levels]
    assert d[1] > d[0]
