"""
PyTorch CNN — MNIST Handwritten Digit Classification
A simple Convolutional Neural Network trained on the MNIST dataset.
"""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

try:
    from MNIST_CNN.src.data import build_dataloaders
    from MNIST_CNN.src.model import SimpleCNN
    from MNIST_CNN.src.training import train_model
except ModuleNotFoundError:
    from src.data import build_dataloaders
    from src.model import SimpleCNN
    from src.training import train_model


def main() -> None:
    """
    Main function to train the SimpleCNN model on the MNIST dataset.
    It sets up the device, data loaders, and calls the training function.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(data_dir = Path(__file__).resolve().parent / "data")

    model = SimpleCNN().to(device)
    train_model(
        model        = model,
        train_loader = train_loader,
        test_loader  = test_loader,
        device = device,
        epochs = 5,
        save_path = Path(__file__).resolve().parent / "cnn_mnist.pth",
    )

    print("\nModel saved to cnn_mnist.pth")


if __name__ == "__main__":
    main()
