import pandas as pd
import pytest
from PIL import Image

from skinlesion.data.dataset import SkinLesionDataset
from skinlesion.labels import code_to_index


@pytest.fixture
def sample(tmp_path):
    """Two small images and a table whose index does not start at 0."""
    Image.new("RGB", (60, 45)).save(tmp_path / "img_a.jpg")
    Image.new("L", (30, 20)).save(tmp_path / "img_b.jpg")  # greyscale
    df = pd.DataFrame({"image_id": ["img_a", "img_b"], "dx": ["nv", "mel"]}, index=[10, 25])
    return df, tmp_path


def test_length_matches_table(sample):
    df, img_dir = sample
    assert len(SkinLesionDataset(df, img_dir)) == 2


def test_image_and_label_stay_paired(sample):
    df, img_dir = sample
    ds = SkinLesionDataset(df, img_dir)

    image, label = ds[0]
    assert image.size == (60, 45)
    assert label == code_to_index("nv")

    image, label = ds[1]
    assert image.size == (30, 20)
    assert image.mode == "RGB"  # greyscale was converted
    assert label == code_to_index("mel")


def test_transform_is_applied(sample):
    df, img_dir = sample
    ds = SkinLesionDataset(df, img_dir, transform=lambda image: image.size)
    assert ds[0][0] == (60, 45)
