# datasets.py

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def make_dataloaders( name: str, batch_size: int, num_workers: int):
    """
    Factory function to create train and validation dataloaders
    for different torchvision datasets.

    Returns:
        train_loader, val_loader, num_classes
    """

    # Get dataset name first to set proper normalization
    name = name.lower()

    # Dataset-specific normalization statistics
    if name in ["cifar10", "cifar100"]:
        norm_mean = [0.491, 0.482, 0.447]
        norm_std = [0.247, 0.244, 0.262]
    else:  # STL10 and others use ImageNet stats
        norm_mean = [0.485, 0.456, 0.406]
        norm_std = [0.229, 0.224, 0.225]

    # Training transforms (with augmentation)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32 if name in ["cifar10", "cifar100"] else 96, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=norm_mean,
            std=norm_std
        )
    ])

    # Validation transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=norm_mean,
            std=norm_std
        )
    ])

    # Dataset Selection
    if name == "cifar10":
        train_set = datasets.CIFAR10(root="./data", train=True, download=True, transform=train_transform)
        val_set = datasets.CIFAR10(root="./data", train=False, download=True, transform=val_transform)
        num_classes = 10

    elif name == "cifar100":
        train_set = datasets.CIFAR100(root="./data", train=True, download=True, transform=train_transform)
        val_set = datasets.CIFAR100(root="./data", train=False, download=True, transform=val_transform)
        num_classes = 100

    elif name == "stl10":
        train_set = datasets.STL10(root="./data", split="train", download=True, transform=train_transform)
        val_set = datasets.STL10(root="./data", split="test", download=True, transform=val_transform)
        num_classes = 10

    else:
        raise ValueError(f"Unsupported dataset: {name}")

    # -----------------------------
    # 3. DataLoaders
    # -----------------------------
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, num_classes