import torch
from torch import nn

from skinlesion.gradcam import grad_cam
from skinlesion.models.resnet import build_resnet18


class BrightSpotModel(nn.Module):
    """Class 0 scores higher for a brighter image, class 1 scores lower."""

    def __init__(self):
        super().__init__()
        self.layer4 = nn.AvgPool2d(32)  # 224x224 -> 7x7

    def forward(self, x):
        brightness = self.layer4(x).mean(dim=(1, 2, 3))
        return torch.stack([brightness, -brightness], dim=1)


def image_with_bright_corner():
    image = torch.zeros(3, 224, 224)
    image[:, :64, :64] = 1.0
    return image.requires_grad_()


def test_heatmap_points_at_the_important_area():
    heatmap = grad_cam(BrightSpotModel(), image_with_bright_corner(), class_index=0)
    assert heatmap[:32, :32].min() > 0.9
    assert heatmap[128:, 128:].max() == 0


def test_area_that_lowers_the_score_is_not_highlighted():
    heatmap = grad_cam(BrightSpotModel(), image_with_bright_corner(), class_index=1)
    assert heatmap.max() == 0


def test_works_with_resnet():
    torch.manual_seed(0)
    model = build_resnet18(pretrained=False)
    heatmap = grad_cam(model, torch.randn(3, 224, 224), class_index=4)
    assert heatmap.shape == (224, 224)
    assert heatmap.min() >= 0
    assert heatmap.max() <= 1
