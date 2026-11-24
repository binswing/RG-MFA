"""A0 / A1 / A1c / A2 / P = ResNet18Features + ScaleProjector + fusion + Linear classifier.  Owner: TV1.
Tests rely on the attribute names self.backbone, self.fusion and self.classifier.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from rgmfa.models.backbone import ResNet18Features
from rgmfa.models.fusion import (
    ConcatFusion,
    GatedFusion,
    Layer4ProjFusion,
    ScaleProjector,
    UniformFusion,
)


def build_fusion(
    fusion: str,
    latent_dim: int = 128,
    gate_hidden: int = 128,
    agreement: str = "leave_one_out",
) -> nn.Module:
    key = fusion.lower()
    if key == "layer4_proj":
        return Layer4ProjFusion(d=latent_dim)
    if key == "uniform":
        return UniformFusion(d=latent_dim)
    if key == "concat":
        return ConcatFusion(d=latent_dim, num_scales=3)
    if key == "gate":
        return GatedFusion(
            d=latent_dim,
            hidden=gate_hidden,
            use_agreement=False,
            agreement=agreement,
        )
    if key == "agreement_gate":
        return GatedFusion(
            d=latent_dim,
            hidden=gate_hidden,
            use_agreement=True,
            agreement=agreement,
        )
    raise ValueError(
        f"Unknown fusion '{fusion}'. Expected one of: "
        "layer4_proj, uniform, concat, gate, agreement_gate."
    )

class MultiScaleClassifier(nn.Module):
    def __init__(
        self,
        fusion: str,
        num_classes: int = 45,
        latent_dim: int = 128,
        gate_hidden: int = 128,
        agreement: str = "leave_one_out",
        weights: str | None = "IMAGENET1K_V1",
    ):
        """fusion: layer4_proj (A0: h4 only, same head) | uniform | concat | gate | agreement_gate"""
        super().__init__()
        self.backbone = ResNet18Features(weights=weights)
        self.projector = (
            ScaleProjector(in_channels=(self.backbone.out_channels[-1],), d=latent_dim, layer_names=("layer4",),)
            if fusion.lower() == "layer4_proj" 
            else ScaleProjector(in_channels=self.backbone.out_channels,d=latent_dim,)
        )
        self.fusion = build_fusion(
            fusion=fusion,
            latent_dim=latent_dim,
            gate_hidden=gate_hidden,
            agreement=agreement,
        )
        self.classifier = nn.Linear(self.fusion.out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """-> {"logits": [B, num_classes], "gates": [B, 3] | None, "agreement": [B, 3] | None}"""
        feats = self.backbone(x)
        h = self.projector(feats)
        z, aux = self.fusion(h)
        logits = self.classifier(z)

        return {
            "logits": logits,
            "gates": aux.get("gates"),
            "agreement": aux.get("agreement"), 
        }
