import pytest
import torch

from skinlesion.models.loss import class_weights


def test_rare_class_gets_larger_weight():
    w = class_weights([0, 0, 0, 1], num_classes=2)
    assert w.tolist() == pytest.approx([4 / 6, 4 / 2])


def test_every_class_gets_the_same_total_weight():
    labels = [0] * 90 + [1] * 9 + [2] * 1
    w = class_weights(labels, num_classes=3)
    counts = torch.tensor([90.0, 9.0, 1.0])
    totals = w * counts
    assert totals.tolist() == pytest.approx([100 / 3] * 3)


def test_missing_class_raises():
    with pytest.raises(ValueError, match="no examples"):
        class_weights([0, 0, 1], num_classes=3)
