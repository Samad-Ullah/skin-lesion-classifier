"""Class weights so that every class counts equally in the loss."""

import torch

from skinlesion.labels import CLASS_CODES


def class_weights(labels: list[int], num_classes: int = len(CLASS_CODES)) -> torch.Tensor:
    """Weight per class = total / (num_classes * class count), as in sklearn's "balanced"."""
    counts = torch.bincount(torch.as_tensor(labels), minlength=num_classes).float()
    if (counts == 0).any():
        raise ValueError(f"Some classes have no examples: {counts.tolist()}")
    return counts.sum() / (num_classes * counts)
