"""Model registry. Every model's forward returns a dict:
    {"logits": [B, 45], "gates": [B, 3] | None, "agreement": [B, 3] | None}
and names its parameters backbone.* / projector.* / fusion.* / classifier.*. The optimizer's param
groups rely on it: backbone.* trains at lr_backbone, the rest (the head) at lr_head, and any other
prefix is an error (rgmfa.engine.trainer.param_groups).
"""
from __future__ import annotations

FUSIONS = ("layer4", "layer4_proj", "uniform", "concat", "gate", "agreement_gate")


def build_model(model_cfg: dict, num_classes: int = 45):
    """fusion == "layer4" -> baseline.ResNet18Classifier (B0/B1/B2);
    anything else -> multiscale.MultiScaleClassifier. model_cfg["weights"] may be None (tests/CI)."""
    backbone = model_cfg.get("backbone", "resnet18")
    if backbone != "resnet18":
        raise ValueError(f"unsupported backbone {backbone!r}; only resnet18 is implemented")
    fusion = model_cfg.get("fusion", "layer4")
    if fusion not in FUSIONS:
        raise ValueError(f"unknown fusion {fusion!r}; expected one of {FUSIONS}")
    weights = model_cfg.get("weights", "IMAGENET1K_V1")

    if fusion == "layer4":
        from .baseline import ResNet18Classifier
        return ResNet18Classifier(num_classes=num_classes, weights=weights)

    from .multiscale import MultiScaleClassifier
    return MultiScaleClassifier(
        fusion=fusion,
        num_classes=num_classes,
        latent_dim=model_cfg.get("latent_dim", 128),
        gate_hidden=model_cfg.get("gate_hidden", 128),
        agreement=model_cfg.get("agreement", "leave_one_out"),
        weights=weights,
    )
