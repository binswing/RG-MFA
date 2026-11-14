"""Model registry. Every model's forward returns a dict:
    {"logits": [B, 45], "gates": [B, 3] | None, "agreement": [B, 3] | None}
"""
from __future__ import annotations

FUSIONS = ("layer4", "layer4_proj", "uniform", "concat", "gate", "agreement_gate")


def build_model(model_cfg: dict, num_classes: int = 45):
    """fusion == "layer4" -> baseline.ResNet18Classifier (B0/B1/B2);
    anything else -> multiscale.MultiScaleClassifier. model_cfg["weights"] may be None (tests/CI)."""
    raise NotImplementedError
