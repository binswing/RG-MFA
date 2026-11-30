"""Checklist 13.1: input [B,3,224,224] -> logits [B,45]; gates on the simplex; gradients reach the head."""
import pytest
import torch

from pathlib import Path
from rgmfa.engine.trainer import HEAD_PREFIXES, param_groups
from rgmfa.models import FUSIONS, build_model
from rgmfa.models.fusion import cross_layer_agreement, GatedFusion
from rgmfa.utils.config import load_config
from rgmfa.losses import gate_balance_loss, total_loss

_REPO = Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize(
    ("cfg_name", "expected_params"),
    [
        ("A0_layer4_proj.yaml", 11_248_237),
        ("A1_uniform.yaml", 11_298_157),
        ("A1c_concat.yaml", 11_309_677),
        ("A2_gate.yaml", 11_347_824),
        ("P_rgmfa.yaml", 11_348_208),
    ],
)
def test_experiment_configs_build_and_match_param_counts(cfg_name, expected_params):
    cfg = load_config(str(_REPO / "configs" / "experiments" / cfg_name))
    model_cfg = {**cfg["model"], "weights": None}
    m = build_model(model_cfg, cfg["data"]["num_classes"])
    assert sum(p.numel() for p in m.parameters()) == expected_params
    groups = param_groups(m, cfg["train"]["lr_backbone"], cfg["train"]["lr_head"])
    assert len(groups) == 2


@pytest.mark.parametrize("fusion", ["uniform", "gate", "agreement_gate"])
def test_two_view_js_and_balance_forward_backward_finite_under_autocast(fusion):
    torch.manual_seed(0)
    m = build_model(
        {"fusion": fusion, "weights": None, "latent_dim": 128, "gate_hidden": 128}, 45
    ).train()
    x_clean = torch.randn(2, 3, 224, 224)
    x_aug = torch.randn(2, 3, 224, 224)
    y = torch.randint(0, 45, (2,))

    for lam in (4.0, 12.0):
        m.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = m(torch.cat([x_clean, x_aug], dim=0))
        lc, la = out["logits"].split(2)
        loss, parts = total_loss(
            lc, la, y, lam=lam, gates=out["gates"], gate_balance_weight=0.5
        )
        assert torch.isfinite(loss)
        assert torch.isfinite(out["logits"]).all()
        assert parts["ce"] >= 0.0 and parts["js"] >= 0.0
        assert (parts["gate_bal"] is None) == (out["gates"] is None)              # None for the ungated A1
        assert parts["gate_bal"] is None or parts["gate_bal"] >= 0.0
        loss.backward()
        for name, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"missing grad on {name}"
                assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
        if out["gates"] is not None:
            g = out["gates"]
            assert g.dtype == torch.float32
            assert torch.isfinite(g).all()
            assert torch.allclose(g.sum(dim=-1), torch.ones(len(g)), atol=1e-5)
            assert (g >= 0.0).all()
        if out["agreement"] is not None:
            a = out["agreement"].float()
            assert torch.isfinite(a).all()
            assert (a >= -1.001).all() and (a <= 1.001).all()


@pytest.mark.parametrize("leave_one_out", [True, False])
def test_agreement_numerical_stability_edge_cases(leave_one_out):
    torch.manual_seed(0)
    cases = [
        torch.zeros(4, 3, 128),
        torch.full((4, 3, 128), 1e-6),
        torch.randn(4, 3, 128) * 1e4,
        (torch.randn(4, 3, 128) * 50.0).half(),
    ]
    for h in cases:
        a = cross_layer_agreement(h, leave_one_out=leave_one_out)
        assert a.shape == (4, 3)
        assert torch.isfinite(a).all()
        assert (a.float() >= -1.001).all() and (a.float() <= 1.001).all()


@pytest.mark.parametrize("use_agreement", [False, True])
def test_gated_fusion_near_uniform_init_and_extreme_inputs(use_agreement):
    torch.manual_seed(0)
    gf = GatedFusion(d=128, hidden=128, use_agreement=use_agreement).eval()

    _, aux_init = gf(torch.randn(16, 3, 128))
    g0 = aux_init["gates"]
    assert g0.dtype == torch.float32
    assert torch.allclose(g0.mean(dim=0), torch.full((3,), 1.0 / 3.0), atol=0.02)

    z_ext, aux_ext = gf(torch.randn(4, 3, 128) * 1e3)
    g_ext = aux_ext["gates"]
    assert torch.isfinite(z_ext).all() and torch.isfinite(g_ext).all()
    assert torch.allclose(g_ext.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert (g_ext >= 0.0).all()


def _toy_gate(balance_weight: float, use_agreement: bool, steps: int = 200) -> torch.Tensor:
    """Only the third scale carries the label (like layer4 vs layer2/3): -> mean gate on the last batch."""
    torch.manual_seed(42)
    gf = GatedFusion(d=32, hidden=32, use_agreement=use_agreement).train()
    head = torch.nn.Linear(32, 10)
    opt = torch.optim.AdamW(list(gf.parameters()) + list(head.parameters()), lr=5e-3, weight_decay=1e-4)
    signal = torch.randn(10, 32)
    for _ in range(steps):
        y = torch.randint(0, 10, (32,))
        h = torch.stack([torch.randn(32, 32), torch.randn(32, 32), signal[y] + 0.1 * torch.randn(32, 32)], dim=1)
        z, aux = gf(h)
        loss = torch.nn.functional.cross_entropy(head(z), y) + balance_weight * gate_balance_loss(aux["gates"])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.isfinite(aux["gates"]).all()
    return aux["gates"].detach().mean(dim=0)


@pytest.mark.parametrize("use_agreement", [False, True])
def test_gated_fusion_with_balance_loss_resists_collapse(use_agreement):
    """Without the balance term the toy gate collapses onto the informative scale; with it, it clearly does not."""
    collapsed = _toy_gate(0.0, use_agreement)
    balanced = _toy_gate(0.25, use_agreement)
    assert collapsed[2] > 0.99
    assert balanced[2] < 0.85 and balanced[:2].min() > 0.05


def test_gate_health_separates_input_conditioning_from_entropy(tmp_path):
    """A uniform gate on every image has maximal entropy but no input conditioning (gate_mi 0)."""
    import math

    import numpy as np
    from scripts.gate_health import gate_health

    clean = np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8], [.1, .1, .8]])
    moved = clean + np.array([-.05, -.05, .1])               # every image moves 0.1 of its weight to layer4
    uniform = np.full((4, 3), 1 / 3)
    path = tmp_path / "predictions_val.npz"
    np.savez(path, conditions=np.array(["clean", "jpeg", "gaussian_blur"]), level_indices=np.array([-1, 2, 2]),
             targets=np.zeros(4, dtype=int), predictions=np.zeros((3, 4), dtype=int),
             gates=np.stack([clean, moved, uniform]))
    clean_row, jpeg_row, blur_row = gate_health(path)["conditions"]
    assert clean_row["gate_mi"] > 0.3 and clean_row["shift"] == 0
    assert jpeg_row["shift"] == pytest.approx(0.1) and jpeg_row["shift_l4"] == pytest.approx(0.1)
    assert blur_row["gate_mi"] == pytest.approx(0, abs=1e-9)
    assert blur_row["gate_entropy"] == pytest.approx(math.log(3))
    assert "agreement_l2" not in clean_row                    # A2: no agreement array
    np.savez(path, conditions=np.array(["clean"]), level_indices=np.array([-1]), targets=np.zeros(4, dtype=int),
             predictions=np.zeros((1, 4), dtype=int))
    with pytest.raises(ValueError, match="no gates"):
        gate_health(path)
