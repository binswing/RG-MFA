"""ResNet-18 feature taps for layer2/3/4.  Owner: TV1 (plan phase 2)."""
from turtle import forward

import torch
import torch.nn as nn

from torchvision.models import ResNet18_Weights, resnet18

class ResNet18Features(nn.Module):
    """forward(x [B,3,224,224]) ->
        {"layer2": [B,128,28,28], "layer3": [B,256,14,14], "layer4": [B,512,7,7]}
    Build from torchvision.models.resnet18(weights=...) and run its stem and layers explicitly
    (simpler and faster than forward hooks)."""

    out_channels: tuple[int, int, int] = (128, 256, 512)
    
    def __init__(
        self, 
        weights: str | ResNet18_Weights | None = "IMAGENET1K_V1"
        ):
        super().__init__()
        resolved = ResNet18_Weights[weights] if isinstance(weights, str) else weights
        net = resnet18(weights=resolved)

        self.conv1   = net.conv1       # conv1   : Conv2d
        self.bn1     = net.bn1         # bn1     : BatchNorm2d
        self.relu    = net.relu        # relu    : ReLU
        self.maxpool = net.maxpool     # maxpool : MaxPool2d
        self.layer1  = net.layer1      # layer1  : Sequential
        self.layer2  = net.layer2      # layer2  : Sequential
        self.layer3  = net.layer3      # layer3  : Sequential
        self.layer4  = net.layer4      # layer4  : Sequential

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return {
            "layer2": f2,
            "layer3": f3,
            "layer4": f4,
        }

