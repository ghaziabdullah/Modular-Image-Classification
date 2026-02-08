# models.py

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.detection import fasterrcnn_resnet50_fpn


# -------------------------------------------------
# 1. Custom Tiny CNN
# -------------------------------------------------
class TinyCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Use adaptive pooling to handle variable input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_pool(x)  # Pool to (B, 64, 1, 1)
        x = self.classifier(x)
        return x


# -------------------------------------------------
# 2. Faster R-CNN Backbone Classifier
# -------------------------------------------------
class FasterRCNNBackboneClassifier(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()

        detector = fasterrcnn_resnet50_fpn(pretrained=pretrained)
        self.backbone = detector.backbone

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Compute feature dimensions dynamically
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            dummy_features = self.backbone(dummy_input)
            feature_map = dummy_features["0"]
            pooled = self.pool(feature_map)
            feature_dim = pooled.view(pooled.size(0), -1).shape[1]
        
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        feature_map = features["0"]

        pooled = self.pool(feature_map)
        pooled = pooled.view(pooled.size(0), -1)

        out = self.fc(pooled)
        return out


# -------------------------------------------------
# 3. Model Factory
# -------------------------------------------------
def make_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False
):
    arch = arch.lower()

    # -----------------------------
    # Tiny CNN
    # -----------------------------
    if arch == "tinycnn":
        model = TinyCNN(num_classes)

    # -----------------------------
    # ConvNeXt Tiny
    # -----------------------------
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(pretrained=pretrained)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)

    # -----------------------------
    # Vision Transformer
    # -----------------------------
    elif arch == "vit_b_16":
        model = models.vit_b_16(pretrained=pretrained)
        in_features = model.heads.head.in_features
        model.heads.head = nn.Linear(in_features, num_classes)

    # -----------------------------
    # Faster R-CNN Backbone
    # -----------------------------
    elif arch == "fasterrcnn_backbone":
        model = FasterRCNNBackboneClassifier(
            num_classes=num_classes,
            pretrained=pretrained
        )

    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    # -----------------------------
    # Freeze Backbone (Optional)
    # -----------------------------
    if freeze_backbone:
        for name, param in model.named_parameters():
            if (
                "classifier" not in name
                and "fc" not in name
                and "heads" not in name
            ):
                param.requires_grad = False

    return model
