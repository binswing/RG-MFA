"""Checklist 13.1: input [B,3,224,224] -> logits [B,45]; gates on the simplex; gradients reach the head."""
import pytest
import torch

from rgmfa.engine.trainer import HEAD_PREFIXES, param_groups
from rgmfa.models import FUSIONS, build_model
from rgmfa.models.fusion import cross_layer_agreement


def _model(fusion):
    cfg = {"fusion": fusion, "weights": None, "latent_dim": 128, "gate_hidden": 128, "agreement": "leave_one_out"}
    return build_model(cfg, num_classes=45)


@pytest.mark.parametrize("fusion", FUSIONS)
def test_logits_shape(fusion):
    m = _model(fusion).eval()
    with torch.inference_mode():
        out = m(torch.randn(2, 3, 224, 224))
    assert out["logits"].shape == (2, 45)
    assert torch.isfinite(out["logits"]).all()


@pytest.mark.parametrize("fusion", ["gate", "agreement_gate"])
def test_gates_on_simplex(fusion):
    out = _model(fusion).eval()(torch.randn(2, 3, 224, 224))
    g = out["gates"]
    assert g.shape == (2, 3) and (g >= 0).all()
    assert torch.allclose(g.sum(1), torch.ones(2), atol=1e-5)


@pytest.mark.parametrize("fusion", FUSIONS)
def test_gradients_reach_head_and_backbone(fusion):
    m = _model(fusion).train()
    m(torch.randn(2, 3, 224, 224))["logits"].sum().backward()
    head = [(n, p) for n, p in m.named_parameters() if n.startswith(HEAD_PREFIXES) and p.requires_grad]
    assert head and all(p.grad is not None for _, p in head)
    if fusion != "layer4":                          # every multi-scale head has a trained projector
        projector = [p for n, p in head if n.startswith("projector.")]
        assert projector and all(p.grad.abs().sum() > 0 for p in projector)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if n.startswith("backbone."))


@pytest.mark.parametrize("fusion", FUSIONS)
def test_every_parameter_lands_in_a_learning_rate_group(fusion):
    m = _model(fusion)
    groups = {g["name"]: g["params"] for g in param_groups(m, 1e-4, 5e-4)}
    assert sum(p.numel() for ps in groups.values() for p in ps) == sum(p.numel() for p in m.parameters())
    m.extra = torch.nn.Linear(2, 2)                 # a module outside the convention is refused
    with pytest.raises(ValueError, match="outside"):
        param_groups(m, 1e-4, 5e-4)


def test_agreement_leave_one_out():
    same = torch.ones(1, 3, 8)
    assert torch.allclose(cross_layer_agreement(same), torch.ones(1, 3), atol=1e-5)
    ortho = torch.eye(3, 8).unsqueeze(0)            # h2, h3, h4 mutually orthogonal
    assert torch.allclose(cross_layer_agreement(ortho), torch.zeros(1, 3), atol=1e-5)
    # the plan's mean-including-self variant is biased: orthogonal scales still "agree" (~0.577)
    assert (cross_layer_agreement(ortho, leave_one_out=False) > 0.5).all()
