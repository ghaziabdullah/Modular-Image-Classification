# eval.py

import argparse
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from Datasets import make_dataloaders
from Models import make_model


# -------------------------------------------------
# 1. Argument Parser
# -------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Evaluate model on validation data")
    
    parser.add_argument("--ckpt", type=str, required=True, 
                        help="Path to model checkpoint (e.g., best_tinycnn_cifar10.pth)")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Number of workers for dataloader")
    
    return parser.parse_args()


# -------------------------------------------------
# 2. Load Model from Checkpoint
# -------------------------------------------------
def load_model_from_checkpoint(ckpt_path, device):
    """
    Load model from a saved checkpoint.
    
    Args:
        ckpt_path: Path to checkpoint file
        device: 'cuda' or 'cpu'
    
    Returns:
        model: The loaded model
        arch: Model architecture name
        dataset: Dataset name
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # Extract metadata
    arch = checkpoint.get("arch", "unknown")
    dataset = checkpoint.get("dataset", "unknown")
    model_state = checkpoint.get("model_state")
    
    print(f"Loaded checkpoint:")
    print(f"  Architecture: {arch}")
    print(f"  Dataset: {dataset}")
    
    # Get number of classes from dataset
    _, _, num_classes = make_dataloaders(name=dataset, batch_size=1, num_workers=0)
    
    # Create model and load weights
    model = make_model(arch=arch, num_classes=num_classes, pretrained=False)
    model.load_state_dict(model_state)
    model = model.to(device)
    model.eval()
    
    return model, arch, dataset, num_classes


# -------------------------------------------------
# 3. Evaluate Model and Get Predictions
# -------------------------------------------------
def evaluate_model(model, dataloader, device):
    """
    Run model inference on validation data.
    Collect all predictions and labels.
    
    Args:
        model: The neural network model
        dataloader: Validation dataloader
        device: 'cuda' or 'cpu'
    
    Returns:
        all_preds: All predicted class labels
        all_labels: All true class labels
    """
    all_preds = []
    all_labels = []
    
    print("Running inference...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            # Collect results
            all_preds.append(predicted.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            
            if (batch_idx + 1) % 50 == 0:
                print(f"  Processed {batch_idx + 1} batches...")
    
    # Concatenate all batches
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    return all_preds, all_labels


# -------------------------------------------------
# 4. Compute Metrics
# -------------------------------------------------
def compute_metrics(y_true, y_pred):
    """
    Compute per-class and global metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        metrics_dict: Dictionary containing all metrics
    """
    metrics_dict = {}
    
    # Get unique classes
    classes = np.unique(y_true)
    num_classes = len(classes)
    
    # Per-class metrics using sklearn
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    
    # Per-class accuracy (for each class, how many were correct)
    accuracy_per_class = []
    for c in classes:
        mask = y_true == c
        class_acc = accuracy_score(y_true[mask], y_pred[mask])
        accuracy_per_class.append(class_acc)
    accuracy_per_class = np.array(accuracy_per_class)
    
    metrics_dict['per_class'] = {
        'accuracy': accuracy_per_class,
        'precision': precision_per_class,
        'recall': recall_per_class,
        'f1': f1_per_class,
        'classes': classes
    }
    
    # Global metrics
    metrics_dict['global'] = {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'macro_recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'macro_f1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'weighted_precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'weighted_recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'weighted_f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics_dict['confusion_matrix'] = cm
    
    return metrics_dict


# -------------------------------------------------
# 5. Plot Confusion Matrix
# -------------------------------------------------
def plot_confusion_matrix(cm, classes, save_path):
    """
    Create and save confusion matrix plot.
    
    Args:
        cm: Confusion matrix array
        classes: List of class labels
        save_path: Where to save the plot
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    
    # Set ticks and labels
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    
    # Set class labels
    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, rotation=45)
    ax.set_yticklabels(classes)
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    
    # Add text annotations if not too many classes
    if len(classes) <= 20:
        for i in range(len(classes)):
            for j in range(len(classes)):
                text = ax.text(j, i, format(cm[i, j], 'd'),
                              ha="center", va="center",
                              color="white" if cm[i, j] > cm.max() / 2 else "black",
                              fontsize=8)
    
    plt.tight_layout()
    
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    plt.close()


# -------------------------------------------------
# 6. Create Results Summary
# -------------------------------------------------
def create_summary_text(metrics, arch, dataset, num_classes):
    """
    Create a formatted summary of metrics.
    
    Args:
        metrics: Metrics dictionary from compute_metrics()
        arch: Model architecture
        dataset: Dataset name
        num_classes: Number of classes
    
    Returns:
        summary_text: Formatted string with all results
    """
    summary_text = ""
    
    # Header
    summary_text += "="*80 + "\n"
    summary_text += f"Experiment: {arch} | Dataset: {dataset}\n"
    summary_text += "="*80 + "\n\n"
    
    # Global Metrics
    summary_text += "GLOBAL METRICS\n"
    summary_text += "-" * 80 + "\n"
    global_metrics = metrics['global']
    summary_text += f"Overall Accuracy: {global_metrics['accuracy']:.4f}\n"
    summary_text += f"Macro Precision:  {global_metrics['macro_precision']:.4f}\n"
    summary_text += f"Macro Recall:     {global_metrics['macro_recall']:.4f}\n"
    summary_text += f"Macro F1:         {global_metrics['macro_f1']:.4f}\n"
    summary_text += f"Weighted Precision: {global_metrics['weighted_precision']:.4f}\n"
    summary_text += f"Weighted Recall:  {global_metrics['weighted_recall']:.4f}\n"
    summary_text += f"Weighted F1:      {global_metrics['weighted_f1']:.4f}\n"
    summary_text += "\n"
    
    # Per-class Metrics
    summary_text += "PER-CLASS METRICS\n"
    summary_text += "-" * 80 + "\n"
    summary_text += f"{'Class':<8} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}\n"
    summary_text += "-" * 80 + "\n"
    
    per_class = metrics['per_class']
    for i, class_id in enumerate(per_class['classes']):
        summary_text += (
            f"{int(class_id):<8} "
            f"{per_class['accuracy'][i]:<12.4f} "
            f"{per_class['precision'][i]:<12.4f} "
            f"{per_class['recall'][i]:<12.4f} "
            f"{per_class['f1'][i]:<12.4f}\n"
        )
    
    summary_text += "\n"
    
    return summary_text


# -------------------------------------------------
# 7. Main Evaluation Script
# -------------------------------------------------
def main():
    args = get_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")
    
    # Load model from checkpoint
    model, arch, dataset, num_classes = load_model_from_checkpoint(args.ckpt, device)
    
    # Load validation data
    print(f"Loading {dataset} dataset...")
    _, val_loader, _ = make_dataloaders(
        name=dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print(f"Validation set loaded: {len(val_loader.dataset)} samples\n")
    
    # Evaluate
    all_preds, all_labels = evaluate_model(model, val_loader, device)
    print(f"Inference complete: {len(all_preds)} predictions\n")
    
    # Compute metrics
    print("Computing metrics...")
    metrics = compute_metrics(all_labels, all_preds)
    print("Metrics computed!\n")
    
    # Create results folder
    results_folder = "part_1_results"
    os.makedirs(results_folder, exist_ok=True)
    
    # Save confusion matrix plot
    cm_save_path = os.path.join(results_folder, f"cn_{arch}_{dataset}.png")
    classes = metrics['per_class']['classes']
    plot_confusion_matrix(metrics['confusion_matrix'], classes, cm_save_path)
    
    # Create summary text
    summary_text = create_summary_text(metrics, arch, dataset, num_classes)
    print(summary_text)
    
    # Save or append to summary.txt
    summary_path = os.path.join(results_folder, "summary.txt")
    with open(summary_path, "a") as f:
        f.write(summary_text)
    
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
