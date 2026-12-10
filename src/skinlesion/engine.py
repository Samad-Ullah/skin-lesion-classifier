"""One epoch of training, and evaluation without learning."""

import torch
from torch import nn
from torch.utils.data import DataLoader

from skinlesion.metrics import compute_metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train on every batch once. Returns the average training loss."""
    model.train()
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: torch.device
) -> dict[str, float]:
    """Loss and metrics on a loader, without changing the model."""
    model.eval()
    total_loss, n = 0.0, 0
    y_true: list[int] = []
    y_pred: list[int] = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)
        n += len(y)
        y_true += y.tolist()
        y_pred += logits.argmax(dim=1).tolist()
    return {"loss": total_loss / n, **compute_metrics(y_true, y_pred)}
