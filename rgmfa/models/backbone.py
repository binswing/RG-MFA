"""ResNet-18 feature taps for layer2/3/4.  Owner: TV1 (plan phase 2)."""
import torch.nn as nn


class ResNet18Features(nn.Module):
    """forward(x [B,3,224,224]) ->
        {"layer2": [B,128,28,28], "layer3": [B,256,14,14], "layer4": [B,512,7,7]}
    Build from torchvision.models.resnet18(weights=...) and run its stem and layers explicitly
    (simpler and faster than forward hooks)."""

    def __init__(self, weights: str | None = "IMAGENET1K_V1"):
        super().__init__()
        raise NotImplementedError
