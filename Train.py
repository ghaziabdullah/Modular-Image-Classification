# train.py

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler

from Datasets import make_dataloaders
from Models import make_model


# -------------------------------------------------
# 0. Set Reproducibility Seed
# -------------------------------------------------
def set_seed(seed=42):
    """
    Set seed for reproducibility (same results every run).
    This ensures consistent behavior across random operations.
    """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# -------------------------------------------------
# 1. Argument Parser (Config via CLI)
# -------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--arch", type=str, default="tinycnn")
    parser.add_argument("--dataset", type=str, default="cifar10")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--use_amp", type=int, default=0)
    parser.add_argument("--use_scheduler", type=int, default=0)
    parser.add_argument("--use_grad_clip", type=int, default=0)
    parser.add_argument("--use_weight_decay", type=int, default=0)
    parser.add_argument("--freeze_backbone", type=int, default=0)

    return parser.parse_args()


# -------------------------------------------------
# 2. Training Function
# -------------------------------------------------
def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    scaler=None,
    use_amp=False,
    grad_clip=None
):
    """
    Train the model for one epoch.
    Returns: average loss and accuracy for the epoch
    """
    model.train()  # Set model to training mode (enables dropout, batch norm updates)
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()  # Clear old gradients

        if use_amp:
            # Mixed Precision: faster + less memory
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()  # Scale loss before backward

            if grad_clip is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)  # Update weights
            scaler.update()  # Update scale factor

        else:
            # Regular training
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()  # Compute gradients

            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()  # Update weights

        running_loss += loss.item()

        # Calculate accuracy
        _, predicted = outputs.max(1)  # Get predicted class
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# -------------------------------------------------
# 2b. Validation Function
# -------------------------------------------------
def validate(
    model,
    dataloader,
    criterion,
    device
):
    """
    Evaluate the model on validation data.
    Returns: average loss and accuracy
    """
    model.eval()  # Set model to evaluation mode (disables dropout, freezes batch norm)
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # Don't compute gradients (faster + saves memory)
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# -------------------------------------------------
# 3. Main Training Script
# -------------------------------------------------
def main():
    args = get_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Dataset
    train_loader, val_loader, num_classes = make_dataloaders(
        name=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Model
    model = make_model(
        arch=args.arch,
        num_classes=num_classes,
        pretrained=True,
        freeze_backbone=bool(args.freeze_backbone)
    ).to(device)

    # Loss
    criterion = nn.CrossEntropyLoss()

    # Optimizer
    weight_decay = 1e-4 if args.use_weight_decay else 0.0
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=weight_decay
    )

    # Scheduler (optional)
    scheduler = None
    if args.use_scheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs
        )

    # AMP
    scaler = GradScaler() if args.use_amp else None

    # Best model tracking
    best_val_acc = 0.0
    best_model_path = f"best_{args.arch}_{args.dataset}.pth"

    # Training Loop
    print(f"\nStarting training: {args.arch} on {args.dataset}")
    print(f"Epochs: {args.epochs}, LR: {args.lr}, AMP: {bool(args.use_amp)}")
    print("-" * 80)

    for epoch in range(args.epochs):
        # Train one epoch
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler=scaler,
            use_amp=bool(args.use_amp),
            grad_clip=1.0 if args.use_grad_clip else None
        )

        # Validate
        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
            device
        )

        # Update scheduler
        if scheduler is not None:
            scheduler.step()

        # Print metrics
        print(
            f"Epoch [{epoch+1:3d}/{args.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "arch": args.arch,
                    "dataset": args.dataset,
                    "epoch": epoch + 1,
                    "val_acc": val_acc
                },
                best_model_path
            )
            print(f"  ✓ Best model saved (Val Acc: {val_acc:.4f})")

    print("-" * 80)
    print(f"Training completed!")
    print(f"Best model saved to: {best_model_path}")
    print(f"Best validation accuracy: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
