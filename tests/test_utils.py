import torch

from rgmfa.engine.trainer import param_groups
from rgmfa.models import build_model
from rgmfa.utils.runlog import collect_meta
from rgmfa.utils.seed import seed_everything


def test_seed_everything_repeats_draws():
    seed_everything(7)
    a = torch.randn(5)
    seed_everything(7)
    assert torch.equal(a, torch.randn(5))


def test_param_groups_split_backbone_and_head():
    m = build_model({"fusion": "layer4", "weights": None})
    groups = {g["name"]: g for g in param_groups(m, 1e-4, 5e-4)}
    n_head = sum(p.numel() for p in groups["head"]["params"])
    assert n_head == 512 * 45 + 45 and groups["head"]["lr"] == 5e-4
    total = sum(p.numel() for p in m.parameters())
    assert sum(p.numel() for p in groups["backbone"]["params"]) == total - n_head


def test_collect_meta_has_core_fields():
    meta = collect_meta()
    for k in ("time_utc", "git_commit", "python", "torch", "torchvision", "cuda", "gpu", "packages"):
        assert k in meta
