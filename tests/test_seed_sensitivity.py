"""scripts/seed_sensitivity.py on small made-up differences."""
import numpy as np
import pytest

from scripts import seed_sensitivity


def test_the_seed_interval_shows_what_the_image_interval_hides():
    """+2, -1 and +2 pp at three seeds, the same for every image: certain for these models, not for new ones."""
    row = seed_sensitivity.summarise("P", "B2", "unseen", np.array([[2.] * 50, [-1.] * 50, [2.] * 50]), 2000,
                                     np.random.default_rng(0))
    assert row["delta_pp"] == 1 and row["seeds_where_a_is_better"] == 2 and row["n_seeds"] == 3
    assert (row["images_ci_low"], row["images_ci_high"]) == pytest.approx((1, 1))
    assert row["images_and_seeds_ci_low"] == pytest.approx(-1) and row["images_and_seeds_ci_high"] == pytest.approx(2)


def test_agreement_check_averages_levels_and_seeds_before_the_threshold(tmp_path):
    table = tmp_path / "gate_distribution.csv"
    lines = ["model_id,seed,signal,layer,condition,level_idx,mean"]
    for seed, shifts in ((42, (.01, .02, .03)), (123, (.02, .02, .02))):
        lines += [f"P,{seed},agreement,2,clean,-1,0.1", f"A2,{seed},gates,2,haze,0,9"]
        lines += [f"P,{seed},agreement,2,haze,{i},{.1 - s}" for i, s in enumerate(shifts)]
        lines += [f"P,{seed},agreement,2,motion_blur,{i},{.1 + s}" for i, s in enumerate((.05, -.05, .0))]
    table.write_text("\n".join(lines), encoding="utf-8")
    rows = {r["family"]: r for r in seed_sensitivity.agreement_check(table)}
    assert rows["haze"]["change"] == pytest.approx(-.02) and rows["haze"]["reaches_threshold"]
    assert rows["motion_blur"]["change"] == pytest.approx(0) and not rows["motion_blur"]["reaches_threshold"]
