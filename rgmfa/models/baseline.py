"""B0/B1/B2: torchvision ResNet-18 with fc -> 45 classes.  Owner: TV3."""
import torch.nn as nn


class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes: int = 45, weights: str | None = "IMAGENET1K_V1"):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        """-> {"logits": [B, num_classes], "gates": None, "agreement": None}"""
        raise NotImplementedError
