import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from skinlesion.engine import evaluate, train_one_epoch


def make_loader():
    """64 random 'images' of 8 numbers; the label is the position of the largest of the first 7."""
    torch.manual_seed(0)
    x = torch.randn(64, 8)
    y = x[:, :7].argmax(dim=1)
    return DataLoader(TensorDataset(x, y), batch_size=8)


def test_training_lowers_the_loss():
    loader = make_loader()
    model = nn.Linear(8, 7)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    device = torch.device("cpu")

    before = evaluate(model, loader, loss_fn, device)["loss"]
    for _ in range(5):
        train_one_epoch(model, loader, loss_fn, optimizer, device)
    after = evaluate(model, loader, loss_fn, device)["loss"]

    assert after < before


def test_evaluate_does_not_change_the_model():
    loader = make_loader()
    model = nn.Linear(8, 7)
    weights_before = model.weight.clone()

    result = evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))

    assert torch.equal(model.weight, weights_before)
    assert {"loss", "balanced_accuracy", "mel_recall"} <= result.keys()
