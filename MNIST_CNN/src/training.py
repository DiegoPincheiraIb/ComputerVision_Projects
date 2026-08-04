from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader


def train_one_epoch(model: nn.Module,
                    loader: DataLoader,
                    optimizer: optim.Optimizer,
                    criterion: nn.Module,
                    device: torch.device) -> float:
    """
    Train the model for one epoch on the given data loader.

    Args:
        model (nn.Module): The neural network model to train.
        loader (DataLoader): DataLoader for the training dataset.
        optimizer (optim.Optimizer): Optimizer for updating model parameters.
        criterion (nn.Module): Loss function to compute the loss.
        device (torch.device): The device to run the training on (CPU or GPU).

    Returns:
        float: The average loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """
    Evaluate the model on the given data loader and return the accuracy.

    Args:
        model (nn.Module): The neural network model to evaluate.
        loader (DataLoader): DataLoader for the dataset to evaluate on.
        device (torch.device): The device to run the evaluation on (CPU or GPU).

    Returns:
        float: The accuracy of the model on the dataset.
    """
    model.eval()
    correct = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
    return correct / len(loader.dataset)


def train_model(model: nn.Module,
                train_loader: DataLoader,
                test_loader: DataLoader,
                device: torch.device,
                epochs: int = 5,
                learning_rate: float = 1e-3,
                save_path: Optional[Union[str, Path]] = None) -> nn.Module:
    """
    Train the given model using the provided training and testing data loaders.

    Args:
        model (nn.Module): The neural network model to train.
        train_loader (DataLoader): DataLoader for the training dataset.
        test_loader (DataLoader): DataLoader for the testing dataset.
        device (torch.device): The device to run the training on (CPU or GPU).
        epochs (int): Number of epochs to train the model. Default is 5.
        learning_rate (float): Learning rate for the optimizer. Default is 1e-3.
        save_path (Optional[Union[str, Path]]): Path to save the trained model.
            If None, the model will not be saved. Default is None.

    Returns:
        nn.Module: The trained model.
    """
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_acc = evaluate(model, test_loader, device)
        scheduler.step()
        print(f"Epoch {epoch}/{epochs}  loss={train_loss:.4f}  test_acc={test_acc:.4f}")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return model
