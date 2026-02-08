# Image Classification Training + ONNX Deployment

A complete, modular PyTorch training and evaluation pipeline for image classification with ONNX export and post-training quantization (PTQ).

## Features

### Part 1: Modular Training & Evaluation Framework
- **🔄 Swappable Backbones**: 4 architecture options (TinyCNN, ConvNeXt, ViT, Faster R-CNN backbone)
- **📊 Swappable Datasets**: 3 torchvision datasets (CIFAR10, CIFAR100, STL10)
- **⚙️ Configurable Training**: Toggle AMP, learning rate scheduler, gradient clipping, weight decay, and backbone freezing
- **📈 Comprehensive Evaluation**: Per-class and global metrics (Accuracy, Precision, Recall, F1)
- **🎯 Confusion Matrix Plots**: Visual understanding of model predictions

### Part 2: Deployment & Optimization
- **🔄 ONNX Export**: Convert PyTorch models to universal ONNX format
- **⚡ Dynamic Quantization**: INT8 quantization without calibration data
- **🎓 Static Quantization**: Calibrated INT8 quantization for better accuracy
- **📊 Comparison Report**: Side-by-side metrics for all 3 model variants

## Setup

### 1. Create Virtual Environment
```bash
conda create -n cv_assignment python=3.10
conda activate cv_assignment
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

Or install manually:
```bash
pip install torch torchvision onnx onnxruntime scikit-learn matplotlib numpy
```

## Quick Start

### Full Pipeline (Recommended)
```bash
# 1. Train model (automatically saves best model)
python Train.py --arch tinycnn --dataset cifar10 --epochs 25

# 2. Evaluate on validation set
python Eval.py --ckpt best_tinycnn_cifar10.pth

# 3. Export to ONNX
python Export_onnx.py --ckpt best_tinycnn_cifar10.pth --output model.onnx

# 4. Quantize and compare
python Quantize.py --onnx model.onnx --ckpt best_tinycnn_cifar10.pth
```

## Detailed Usage

### Training (Train.py)

**Basic training:**
```bash
python Train.py --arch tinycnn --dataset cifar10 --epochs 20
```

**Advanced training with all features enabled:**
```bash
python Train.py \
  --arch convnext_tiny \
  --dataset cifar10 \
  --epochs 30 \
  --batch_size 128 \
  --lr 0.001 \
  --use_amp 1 \
  --use_scheduler 1 \
  --use_grad_clip 1 \
  --use_weight_decay 1 \
  --seed 42
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--arch` | str | tinycnn | Model: tinycnn, convnext_tiny, vit_b_16, fasterrcnn_backbone |
| `--dataset` | str | cifar10 | Dataset: cifar10, cifar100, stl10 |
| `--epochs` | int | 10 | Number of training epochs |
| `--batch_size` | int | 64 | Batch size for training |
| `--lr` | float | 1e-3 | Learning rate |
| `--num_workers` | int | 0 | DataLoader workers (set to 4+ on multi-core systems) |
| `--seed` | int | 42 | Random seed for reproducibility |
| `--use_amp` | int | 0 | Enable Mixed Precision Training (faster on GPU) |
| `--use_scheduler` | int | 0 | Enable Cosine Annealing LR scheduler |
| `--use_grad_clip` | int | 0 | Enable gradient clipping (prevents exploding gradients) |
| `--use_weight_decay` | int | 0 | Enable L2 regularization (AdamW) |
| `--freeze_backbone` | int | 0 | Freeze backbone for transfer learning |

**Output:**
- `best_{arch}_{dataset}.pth` - Best model checkpoint (auto-saved)

**Example for different architectures:**
```bash
# ConvNeXt with scheduler and AMP
python Train.py --arch convnext_tiny --dataset cifar10 --epochs 25 --use_scheduler 1 --use_amp 1

# ViT with transfer learning (freeze backbone, fine-tune head)
python Train.py --arch vit_b_16 --dataset cifar100 --epochs 20 --freeze_backbone 1 --lr 0.0001

# Faster R-CNN backbone classifier
python Train.py --arch fasterrcnn_backbone --dataset stl10 --epochs 30 --use_weight_decay 1

# Tiny CNN (baseline, lightweight)
python Train.py --arch tinycnn --dataset cifar10 --epochs 15
```

---

### Evaluation (Eval.py)

**Basic evaluation:**
```bash
python Eval.py --ckpt best_tinycnn_cifar10.pth
```

**With custom batch size:**
```bash
python Eval.py --ckpt best_tinycnn_cifar10.pth --batch_size 256 --num_workers 4
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--ckpt` | str | required | Path to checkpoint file |
| `--batch_size` | int | 128 | Batch size for evaluation |
| `--num_workers` | int | 0 | DataLoader workers |

**Output:**
- `part_1_results/summary.txt` - Metrics report (appended)
- `part_1_results/cn_{arch}_{dataset}.png` - Confusion matrix plot

**Report Format:**
```
================================================================================
Experiment: tinycnn | Dataset: cifar10
================================================================================

GLOBAL METRICS
---
Overall Accuracy: 0.8234
Macro Precision:  0.8245
Macro Recall:     0.8234
Macro F1:         0.8239
...

PER-CLASS METRICS
---
Class    Accuracy    Precision    Recall       F1
0        0.8900      0.8700       0.8500       0.8595
1        0.7800      0.7600       0.8000       0.7795
...
```

---

### ONNX Export (Export_onnx.py)

**Basic export:**
```bash
python Export_onnx.py --ckpt best_tinycnn_cifar10.pth --output model.onnx
```

**Custom output path:**
```bash
python Export_onnx.py --ckpt best_tinycnn_cifar10.pth --output ./onnx_models/tinycnn.onnx
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--ckpt` | str | required | Path to PyTorch checkpoint |
| `--output` | str | model.onnx | Output ONNX model path |

**Output:**
- `model.onnx` - The exported ONNX model (FP32)

**What it does:**
1. Loads PyTorch checkpoint
2. Exports to ONNX format with proper dynamic batch size support
3. Verifies the ONNX model is valid
4. Prints model summary

---

### Quantization & Comparison (Quantize.py)

**Complete quantization pipeline:**
```bash
python Quantize.py --onnx model.onnx --ckpt best_tinycnn_cifar10.pth
```

**Custom calibration:**
```bash
python Quantize.py \
  --onnx model.onnx \
  --ckpt best_tinycnn_cifar10.pth \
  --batch_size 256 \
  --calibration_size 500
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--onnx` | str | required | Path to ONNX model (FP32) |
| `--ckpt` | str | required | Path to PyTorch checkpoint |
| `--batch_size` | int | 128 | Batch size for evaluation |
| `--num_workers` | int | 0 | DataLoader workers |
| `--calibration_size` | int | 100 | Samples for static quantization calibration |

**Output:**
- `model_int8_dynamic.onnx` - Dynamic quantized model (no calibration)
- `model_int8_static.onnx` - Static quantized model (with calibration)
- `part_2_results/summary.txt` - Comparison report

**Comparison Report Format:**
```
==========================================================================================
Model Comparison: tinycnn on cifar10
==========================================================================================

Model Artifact            Accuracy        Macro F1        Weighted F1    
PyTorch FP32              0.6259          0.6251          0.6251
ONNX INT8 Dynamic         0.6240          0.6234          0.6234
ONNX INT8 Static          0.6261          0.6253          0.6253
```

**What it does:**
1. Evaluates original PyTorch FP32 model
2. Creates dynamic quantized ONNX (INT8, fast, no calibration)
3. Creates static quantized ONNX (INT8, needs calibration)
4. Evaluates all 3 models and compares metrics
5. Generates comparison report

---

## Complete Workflow Example

```bash
# Train multiple models to show modularity
python Train.py --arch tinycnn --dataset cifar10 --epochs 20
python Train.py --arch convnext_tiny --dataset cifar10 --epochs 25 --use_amp 1
python Train.py --arch vit_b_16 --dataset stl10 --epochs 20

# Evaluate all models
python Eval.py --ckpt best_tinycnn_cifar10.pth
python Eval.py --ckpt best_convnext_tiny_cifar10.pth
python Eval.py --ckpt best_vit_b_16_stl10.pth

# Pick best model for deployment
python Export_onnx.py --ckpt best_tinycnn_cifar10.pth --output model.onnx

# Quantize and compare
python Quantize.py --onnx model.onnx --ckpt best_tinycnn_cifar10.pth
```

## Results Structure

```
├── part_1_results/
│   ├── summary.txt                 # Evaluation metrics for all models
│   ├── cn_tinycnn_cifar10.png      # Confusion matrix plots
│   ├── cn_convnext_tiny_cifar10.png
│   └── cn_vit_b_16_stl10.png
│
├── part_2_results/
│   └── summary.txt                 # Quantization comparison report
│
├── best_tinycnn_cifar10.pth        # Saved model checkpoints
├── best_convnext_tiny_cifar10.pth
├── best_vit_b_16_stl10.pth
│
├── model.onnx                      # ONNX exports
├── model_int8_dynamic.onnx         # Quantized variants
└── model_int8_static.onnx
```

## Supported Configurations

### Architectures
1. **TinyCNN** - Custom lightweight convolutional network (~50K parameters)
2. **ConvNeXt Tiny** - Modern convolutional network (~29M parameters)
3. **Vision Transformer (ViT B/16)** - Transformer-based (~86M parameters)
4. **Faster R-CNN Backbone** - Detection backbone repurposed for classification (~37M parameters)

### Datasets
1. **CIFAR10** - 60,000 32×32 RGB images, 10 classes
2. **CIFAR100** - 60,000 32×32 RGB images, 100 classes
3. **STL10** - 105,000 96×96 RGB images, 10 classes

### Training Features
- **AMP (Automatic Mixed Precision)**: Trains faster with less GPU memory
- **LR Scheduler**: Cosine annealing reduces learning rate over time
- **Gradient Clipping**: Prevents exploding gradients
- **Weight Decay**: L2 regularization to prevent overfitting
- **Backbone Freezing**: Transfer learning mode (freeze backbone, train head)
- **Seed Control**: Reproducible results

## Performance Tips

### For Faster Training:
```bash
python Train.py --arch tinycnn --dataset cifar10 --epochs 20 \
  --use_amp 1 --batch_size 256 --num_workers 4
```

### For Better Accuracy:
```bash
python Train.py --arch convnext_tiny --dataset cifar10 --epochs 50 \
  --use_scheduler 1 --use_weight_decay 1 --lr 0.0001
```

### For Limited GPU Memory:
```bash
python Train.py --arch tinycnn --dataset cifar10 --epochs 30 \
  --batch_size 32 --use_amp 1
```

## Troubleshooting

### CUDA Out of Memory
- Reduce `--batch_size`
- Enable AMP: `--use_amp 1`
- Use smaller model: `--arch tinycnn`

### Slow Training
- Enable AMP: `--use_amp 1`
- Increase `--num_workers` (if CPU has cores available)
- Use smaller dataset: `--dataset cifar10` instead of cifar100

### Quantization Fails
- The code includes fallback handling (will use FP32 if quantization fails)
- Try smaller `--calibration_size`: `--calibration_size 50`

## Project Structure

```
Assignment 2/
├── Datasets.py          # Dataset factory (CIFAR10, CIFAR100, STL10)
├── Models.py            # Model factory (4 architectures)
├── Train.py             # Training pipeline with toggles
├── Eval.py              # Evaluation + metrics + confusion matrix
├── Export_onnx.py       # PyTorch → ONNX conversion
├── Quantize.py          # ONNX quantization + comparison
├── requirements.txt     # Dependencies
├── README.md            # This file
└── Utils/               # Optional utilities
```

## Assignment Requirements Coverage

### ✅ Part 1: Training + Evaluation Framework
- [x] 4 swappable backbone options
- [x] 3 swappable datasets
- [x] 6 training toggles (AMP, scheduler, grad clip, weight decay, freeze backbone, seed)
- [x] Per-class metrics (accuracy, precision, recall, F1)
- [x] Global metrics (macro/weighted averages)
- [x] Confusion matrix plots
- [x] Formatted results: `part_1_results/summary.txt` and `cn_{arch}_{dataset}.png`

### ✅ Part 2: ONNX + PTQ Deployment
- [x] ONNX FP32 export
- [x] Dynamic INT8 quantization
- [x] Static INT8 quantization with calibration
- [x] Comparison metrics (Accuracy, Macro F1, Weighted F1)
- [x] Results: `part_2_results/summary.txt`

## Command Cheat Sheet

```bash
# Training
python Train.py --arch tinycnn --dataset cifar10 --epochs 20
python Train.py --arch convnext_tiny --dataset cifar10 --epochs 30 --use_amp 1
python Train.py --arch vit_b_16 --dataset stl10 --epochs 25
python Train.py --arch fasterrcnn_backbone --dataset cifar100 --epochs 20

# Evaluation
python Eval.py --ckpt best_tinycnn_cifar10.pth
python Eval.py --ckpt best_convnext_tiny_cifar10.pth --batch_size 256

# Export & Quantize
python Export_onnx.py --ckpt best_tinycnn_cifar10.pth --output model.onnx
python Quantize.py --onnx model.onnx --ckpt best_tinycnn_cifar10.pth
```

## References

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [ONNX Documentation](https://onnx.ai/)
- [ONNX Runtime Quantization](https://onnxruntime.ai/docs/performance/quantization/quantization-overview.html)
- [TorchVision Models](https://pytorch.org/vision/stable/models.html)

## License

MIT License - Feel free to use this for educational purposes.
