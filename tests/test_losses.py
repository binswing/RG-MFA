"""Checklist 13.1: CE and JS finite; lambda=0 reduces to B1's loss."""
import math

import torch

from rgmfa.losses import ce_two_view, js_consistency, total_loss


def test_js_zero_for_identical_predictions():
    z = torch.randn(4, 45)
    assert js_consistency(z, z).abs() < 1e-6


def test_js_nonnegative_bounded_symmetric():
    a, b = torch.randn(8, 45), torch.randn(8, 45)
    js = js_consistency(a, b)
    assert 0 <= js <= math.log(2) + 1e-6
    assert torch.allclose(js, js_consistency(b, a), atol=1e-6)


def test_js_finite_for_extreme_and_half_precision_logits():
    a, b = torch.randn(4, 45) * 1e3, torch.randn(4, 45) * 1e3
    assert torch.isfinite(js_consistency(a, b))
    assert torch.isfinite(js_consistency(a.half(), b.half()))


def test_lambda_zero_equals_ce():
    a, b, y = torch.randn(4, 45), torch.randn(4, 45), torch.randint(0, 45, (4,))
    loss, parts = total_loss(a, b, y, lam=0.0)
    assert torch.allclose(loss, ce_two_view(a, b, y))
    assert {"ce", "js"} <= set(parts)
