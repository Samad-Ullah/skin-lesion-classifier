"""ResNet-18 pretrained on ImageNet, with a new output layer for our classes."""

from torch import nn
from torchvision.models import ResNet, ResNet18_Weights, resnet18

from skinlesion.labels import CLASS_CODES


def build_resnet18(num_classes: int = len(CLASS_CODES), pretrained: bool = True) -> ResNet:
    """ResNet-18 that outputs one score (logit) per class."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
