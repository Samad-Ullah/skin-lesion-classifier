import numpy as np
import pytest
import torch
from PIL import Image

from skinlesion.data.transforms import RandomColourCast, eval_transform, train_transform


@pytest.fixture
def image():
    """A noisy image of HAM10000 size, the same in every run."""
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, size=(450, 600, 3), dtype=np.uint8))


@pytest.mark.parametrize("make_transform", [train_transform, eval_transform])
def test_output_is_what_resnet_expects(image, make_transform):
    x = make_transform()(image)
    assert x.shape == (3, 224, 224)
    assert x.dtype == torch.float32


def test_eval_is_always_the_same(image):
    tf = eval_transform()
    assert torch.equal(tf(image), tf(image))


def test_train_changes_every_time(image):
    tf = train_transform()
    assert not torch.equal(tf(image), tf(image))


def test_white_image_is_normalised():
    white = Image.new("RGB", (600, 450), color=(255, 255, 255))
    x = eval_transform()(white)
    assert x[0].mean().item() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_colour_cast_changes_channels_separately():
    torch.manual_seed(0)
    grey = torch.full((3, 4, 4), 0.5)
    x = RandomColourCast(0.25)(grey)
    assert x.min() >= 0.5 * 0.75
    assert x.max() <= 0.5 * 1.25
    red, green, blue = x[:, 0, 0].tolist()
    assert len({red, green, blue}) == 3
    assert torch.equal(x[0], torch.full((4, 4), red))


def test_colour_cast_zero_changes_nothing():
    image = torch.rand(3, 4, 4)
    assert torch.equal(RandomColourCast(0.0)(image), image)
