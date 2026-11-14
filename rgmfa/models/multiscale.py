"""A0 / A1 / A1c / A2 / P = ResNet18Features + ScaleProjector + fusion + Linear classifier.  Owner: TV1.
Tests rely on the attribute names self.backbone, self.fusion and self.classifier.
"""
import torch.nn as nn


class MultiScaleClassifier(nn.Module):
    def __init__(self, fusion: str, num_classes: int = 45, latent_dim: int = 128,
                 gate_hidden: int = 128, agreement: str = "leave_one_out",
                 weights: str | None = "IMAGENET1K_V1"):
        """fusion: layer4_proj (A0: h4 only, same head) | uniform | concat | gate | agreement_gate"""
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """-> {"logits": [B, num_classes], "gates": [B, 3] | None, "agreement": [B, 3] | None}"""
        raise NotImplementedError
