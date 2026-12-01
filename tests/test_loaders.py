import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import RandomSampler

from skinlesion.data.loaders import make_loaders


@pytest.fixture
def loaders(tmp_path):
    """5 train, 3 val and 2 test images of random noise."""
    rng = np.random.default_rng(0)
    split = ["train"] * 5 + ["val"] * 3 + ["test"] * 2
    ids = [f"img_{i}" for i in range(len(split))]
    for image_id in ids:
        pixels = rng.integers(0, 256, size=(450, 600, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / f"{image_id}.jpg")
    df = pd.DataFrame({"image_id": ids, "dx": "nv", "split": split})
    return make_loaders(df, tmp_path, batch_size=4, num_workers=0)


def test_only_train_and_val_with_the_right_sizes(loaders):
    assert set(loaders) == {"train", "val"}
    assert len(loaders["train"].dataset) == 5
    assert len(loaders["val"].dataset) == 3


def test_batch_shapes(loaders):
    x, y = next(iter(loaders["train"]))
    assert x.shape == (4, 3, 224, 224)
    assert y.shape == (4,)
    assert y.dtype == torch.int64


def test_val_uses_the_fixed_transform(loaders):
    ds = loaders["val"].dataset
    assert torch.equal(ds[0][0], ds[0][0])


def test_train_uses_the_random_transform(loaders):
    ds = loaders["train"].dataset
    assert not torch.equal(ds[0][0], ds[0][0])


def test_only_train_is_shuffled(loaders):
    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert not isinstance(loaders["val"].sampler, RandomSampler)
