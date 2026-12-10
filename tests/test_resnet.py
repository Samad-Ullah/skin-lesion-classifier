import pytest
import torch

from skinlesion.models.resnet import build_resnet18


@pytest.fixture
def model():
    torch.manual_seed(0)
    return build_resnet18(pretrained=False)


def test_one_score_per_class(model):
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 7)


def test_every_parameter_gets_a_gradient(model):
    logits = model(torch.randn(2, 3, 224, 224))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([4, 5]))
    loss.backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing == []
