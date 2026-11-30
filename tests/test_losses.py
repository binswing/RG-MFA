"""Checklist 13.1: CE and JS finite; lambda=0 reduces to B1's loss."""
import math

import pytest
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

def test_gate_balance_loss_bounds_and_fp16():
    import math
    from rgmfa.losses import gate_balance_loss

    uniform = torch.full((8, 3), 1.0 / 3.0)
    collapsed = torch.tensor([[0.0, 0.0, 1.0]] * 8)
    assert gate_balance_loss(uniform).item() == pytest.approx(0.0, abs=1e-6)
    assert gate_balance_loss(collapsed).item() == pytest.approx(math.log(3.0), abs=1e-4)
    assert torch.isfinite(gate_balance_loss(collapsed.half()))


def test_total_loss_includes_gate_balance_when_enabled():
    from rgmfa.losses import gate_balance_loss, total_loss

    lc = torch.randn(4, 45)
    la = torch.randn(4, 45)
    y = torch.randint(0, 45, (4,))
    gates = torch.tensor([[0.05, 0.05, 0.90]] * 4)

    base, parts0 = total_loss(lc, la, y, lam=4.0, gates=gates, gate_balance_weight=0.0)
    with_bal, parts1 = total_loss(lc, la, y, lam=4.0, gates=gates, gate_balance_weight=0.5)
    expected = base + 0.5 * gate_balance_loss(gates)
    assert parts0["gate_bal"] == pytest.approx(float(gate_balance_loss(gates)))   # logged, not trained on
    assert parts1["gate_bal"] == parts0["gate_bal"] > 0.0
    assert torch.allclose(with_bal, expected, atol=1e-6)
    assert total_loss(lc, la, y, lam=4.0)[1]["gate_bal"] is None                  # no gate (B2)


def test_gate_balance_applies_without_consistency():
    """lam == 0 must not skip the balance term (it once returned before adding it)."""
    from rgmfa.losses import gate_balance_loss, total_loss

    lc, la, y = torch.randn(4, 45), torch.randn(4, 45), torch.randint(0, 45, (4,))
    gates = torch.tensor([[0.0, 0.0, 1.0]] * 4, requires_grad=True)
    loss, parts = total_loss(lc, la, y, lam=0.0, gates=gates, gate_balance_weight=0.5)
    assert torch.allclose(loss, ce_two_view(lc, la, y) + 0.5 * gate_balance_loss(gates))
    assert parts["gate_bal"] == pytest.approx(math.log(3.0), abs=1e-4)
    loss.backward()
    assert gates.grad is not None and gates.grad.abs().sum() > 0
