"""Grad-CAM: which area of an image raised the score of one class."""

import torch
from torch.nn import functional as F
from torchvision.models import ResNet


def grad_cam(model: ResNet, image: torch.Tensor, class_index: int) -> torch.Tensor:
    """Heatmap with values 0..1 and the same height and width as image (3 x H x W)."""
    model.eval()
    saved = []
    hook = model.layer4.register_forward_hook(lambda module, args, output: saved.append(output))
    logits = model(image.unsqueeze(0))
    hook.remove()

    maps = saved[0]
    grads = torch.autograd.grad(logits[0, class_index], maps)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    heatmap = (weights * maps).sum(dim=1, keepdim=True).relu()

    heatmap = F.interpolate(heatmap, size=image.shape[1:], mode="bilinear", align_corners=False)
    heatmap = heatmap[0, 0].detach()
    return heatmap / heatmap.max().clamp(min=1e-8)
