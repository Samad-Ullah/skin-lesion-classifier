"""Image preprocessing: random for training, fixed for validation and test."""

from torchvision import transforms as T

IMAGE_SIZE = 224

# Channel statistics of ImageNet, the dataset the pretrained ResNet learned from.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform() -> T.Compose:
    """Random crop, flips and colour changes, different on every call."""
    return T.Compose(
        [
            T.RandomResizedCrop(IMAGE_SIZE, scale=(0.4, 0.75), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform() -> T.Compose:
    """Same result every time, for validation and test."""
    return T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(IMAGE_SIZE),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
