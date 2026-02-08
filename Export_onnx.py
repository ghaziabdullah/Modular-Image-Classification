# export_onnx.py

import argparse
import os
import torch
import onnx

from Models import make_model
from Datasets import make_dataloaders


# -------------------------------------------------
# 1. Argument Parser
# -------------------------------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Export PyTorch model to ONNX format")
    
    parser.add_argument("--ckpt", type=str, required=True,
                        help="Path to checkpoint file (e.g., best_tinycnn_cifar10.pth)")
    parser.add_argument("--output", type=str, default="model.onnx",
                        help="Output ONNX model path")
    
    return parser.parse_args()


# -------------------------------------------------
# 2. Load Model from Checkpoint
# -------------------------------------------------
def load_checkpoint(ckpt_path, device):
    """
    Load PyTorch model from checkpoint.
    
    Args:
        ckpt_path: Path to checkpoint
        device: 'cuda' or 'cpu'
    
    Returns:
        model: The loaded model
        arch: Architecture name
        dataset: Dataset name
        num_classes: Number of classes
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    checkpoint = torch.load(ckpt_path, map_location=device)
    arch = checkpoint["arch"]
    dataset = checkpoint["dataset"]
    
    # Get number of classes
    _, _, num_classes = make_dataloaders(name=dataset, batch_size=1, num_workers=0)
    
    # Create model
    model = make_model(arch=arch, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    model.eval()
    
    return model, arch, dataset, num_classes


# -------------------------------------------------
# 3. Export to ONNX
# -------------------------------------------------
def export_to_onnx(model, num_classes, dataset, output_path, device):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model
        num_classes: Number of output classes
        dataset: Dataset name (determines input size)
        output_path: Where to save ONNX model
        device: 'cuda' or 'cpu'
    """
    # Determine input size based on dataset
    if dataset.lower() in ["cifar10", "cifar100"]:
        input_size = (1, 3, 32, 32)
    elif dataset.lower() == "stl10":
        input_size = (1, 3, 96, 96)
    else:
        input_size = (1, 3, 224, 224)  # Default for unknown datasets
    
    print(f"Input size: {input_size}")
    
    # Create dummy input
    dummy_input = torch.randn(*input_size).to(device)
    
    # Export to ONNX
    print(f"\nExporting to ONNX: {output_path}")
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['images'],
        output_names=['logits'],
        dynamic_axes={
            'images': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        },  # Allow variable batch size for both input and output
        opset_version=13,
        do_constant_folding=True,
        verbose=False
    )
    
    print(f"✓ ONNX model exported successfully!")
    
    # Verify ONNX model
    print(f"Verifying ONNX model...")
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print(f"✓ ONNX model is valid!")
    
    return output_path


# -------------------------------------------------
# 4. Main Script
# -------------------------------------------------
def main():
    args = get_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")
    
    # Load checkpoint
    print("Loading checkpoint...")
    model, arch, dataset, num_classes = load_checkpoint(args.ckpt, device)
    print(f"Loaded: {arch} on {dataset} (num_classes={num_classes})\n")
    
    # Export to ONNX
    export_to_onnx(model, num_classes, dataset, args.output, device)
    
    print(f"\nExport Summary:")
    print(f"  PyTorch checkpoint: {args.ckpt}")
    print(f"  ONNX model: {args.output}")
    print(f"  Model: {arch}")
    print(f"  Dataset: {dataset}")


if __name__ == "__main__":
    main()
