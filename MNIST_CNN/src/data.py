from __future__ import annotations

from pathlib import Path
from typing import Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_transforms() -> transforms.Compose:
    """
    Builds a composition of transformations for the MNIST dataset.
    Returns:
        transforms.Compose: A composition of transformations
        including conversion to tensor and normalization.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def build_dataloaders(data_dir: str | Path | None = None,
                      batch_size:      int = 128,
                      test_batch_size: int = 256,
                      num_workers: int = 2,
                      download: bool = True) -> Tuple[DataLoader, DataLoader]:
    """
    Builds DataLoaders for the MNIST dataset.

    Args:
        data_dir (str | Path | None): Directory to store the MNIST dataset.
        batch_size (int): Batch size for the training DataLoader.
        test_batch_size (int): Batch size for the test DataLoader.
        num_workers (int): Number of subprocesses to use for data loading.
        download (bool): Whether to download the dataset if not present.
    Returns:
        Tuple[DataLoader, DataLoader]: A tuple containing the training and test DataLoaders.
    """
    root = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent / "data"
    root.mkdir(parents=True, exist_ok=True)

    transform = build_transforms()
    train_ds = datasets.MNIST(str(root), train = True,
                              download  = download,
                              transform = transform)
    test_ds  = datasets.MNIST(str(root), train = False,
                              download  = download,
                              transform = transform)

    train_loader = DataLoader(train_ds,
                              batch_size  = batch_size,
                              shuffle     = True,
                              num_workers = num_workers)
    test_loader = DataLoader(test_ds,
                              batch_size  = test_batch_size,
                              shuffle     = False,
                              num_workers = num_workers)
    return train_loader, test_loader
