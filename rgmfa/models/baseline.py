"""B0/B1/B2: torchvision ResNet-18 with fc -> 45 classes.  Owner: TV3."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Classifier(nn.Module):
    """ImageNet-pretrained ResNet-18 whose 1000-way fc is replaced by a new `num_classes`-way Linear.

    Submodules follow the naming used by every model in this repo, so the trainer can build
    optimizer param groups by prefix:
        backbone.*   -> lr_backbone  (conv stem, layer1-4, avgpool; fc replaced by Identity)
        classifier.* -> lr_head      (Linear(512, num_classes), default PyTorch init)
    """

    def __init__(self, num_classes: int = 45, weights: str | None = "IMAGENET1K_V1"):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights[weights] if weights else None)
        in_features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> dict:
        """x [B, 3, 224, 224] (ImageNet-normalised) -> {"logits": [B, num_classes], "gates": None, "agreement": None}"""
        return {"logits": self.classifier(self.backbone(x)), "gates": None, "agreement": None}
