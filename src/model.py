"""
model.py
--------
Unified Deepfake Detection Model Factory supporting:
  1. ResNet-50 (Deep Residual Learning)
  2. EfficientNet-B0 (Compound Scaled CNN)
  3. Xception-style Net (compact custom depthwise-separable CNN, trained from scratch)
"""

import torch
import torch.nn as nn
from torchvision import models


# =====================================================================
# 1. XCEPTION ARCHITECTURE (Depthwise Separable Convolutions)
# =====================================================================
class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class XceptionDetector(nn.Module):
    """
    Compact Xception-inspired CNN built from depthwise-separable convolutions.
    NOTE: this is a small custom network trained from scratch with no pretrained
    weights. It is NOT the original Xception (36 conv layers, ImageNet-pretrained)
    used in the FaceForensics++ paper. For that, use
    timm.create_model("legacy_xception", pretrained=True, num_classes=2).
    """
    def __init__(self, num_classes=2):
        super().__init__()
        # Entry Flow
        self.entry = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        # Middle Flow Blocks
        self.block1 = nn.Sequential(
            SeparableConv2d(64, 128),
            SeparableConv2d(128, 128),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        self.residual1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(128)
        )

        self.block2 = nn.Sequential(
            SeparableConv2d(128, 256),
            SeparableConv2d(256, 256),
            nn.MaxPool2d(3, stride=2, padding=1)
        )
        self.residual2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(256)
        )

        # Exit Flow
        self.exit_flow = nn.Sequential(
            SeparableConv2d(256, 512),
            SeparableConv2d(512, 728),
            SeparableConv2d(728, 1024),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Classification Head
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.entry(x)
        x = self.block1(x) + self.residual1(x)
        x = self.block2(x) + self.residual2(x)
        x = self.exit_flow(x)
        return self.fc(x)


# =====================================================================
# 2. MODEL BUILDER FACTORY
# =====================================================================
def build_model(model_name: str = "resnet50", freeze_backbone: bool = True, num_classes: int = 2,
                pretrained: bool = True) -> nn.Module:
    """
    Build a deepfake classifier for any of the supported architectures:
      - 'resnet50' (Default ResNet-50)
      - 'efficientnet' (EfficientNet-B0)
      - 'xception' (Xception Net)
      - 'resnet18' (Lightweight baseline)

    Set pretrained=False for inference: the weights come from your checkpoint,
    so there is no need to download the ImageNet weights.
    """
    name = model_name.lower().replace("-", "").replace("_", "")

    if "resnet50" in name:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)

        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False

        in_features = model.fc.in_features  # 2048
        model.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        model.model_type = "resnet50"
        return model

    elif "efficientnet" in name:
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)

        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False

        in_features = model.classifier[1].in_features  # 1280
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )
        model.model_type = "efficientnet"
        return model

    elif "xception" in name:
        model = XceptionDetector(num_classes=num_classes)
        model.model_type = "xception"
        return model

    elif "resnet18" in name:
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)

        if freeze_backbone:
            for p in model.parameters():
                p.requires_grad = False

        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        model.model_type = "resnet18"
        return model

    else:
        raise ValueError(f"Unsupported model: '{model_name}'. Choose 'resnet50', 'efficientnet', or 'xception'.")


def unfreeze_last_block(model: nn.Module) -> nn.Module:
    """
    Unfreezes the top layers / stage for stage-2 fine-tuning.
    """
    model_type = getattr(model, "model_type", "resnet50")

    if model_type in ["resnet50", "resnet18"]:
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True

    elif model_type == "efficientnet":
        # Unfreeze the last MBConv stage (features[6], features[7]) and the final
        # 1x1 conv (features[8], also the Grad-CAM target layer), plus the classifier.
        for block in model.features[6:]:
            for param in block.parameters():
                param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif model_type == "xception":
        for param in model.parameters():
            param.requires_grad = True

    return model


def set_frozen_bn_eval(model: nn.Module) -> None:
    """
    Put BatchNorm layers whose parameters are frozen into eval mode so their running
    statistics are not silently updated while the backbone is "frozen".
    Call this right after model.train() during stage 1.
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            params = list(m.parameters())
            if params and not any(p.requires_grad for p in params):
                m.eval()


def load_checkpoint(model_name: str, path: str, device) -> nn.Module:
    """
    Build the architecture (no ImageNet download) and load a trained checkpoint.
    Uses weights_only=True so an untrusted .pt cannot execute code.
    """
    model = build_model(model_name=model_name, freeze_backbone=False, pretrained=False)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def get_target_gradcam_layer(model: nn.Module):
    """
    Returns the target convolutional layer for Grad-CAM explainability
    based on the model architecture.
    """
    model_type = getattr(model, "model_type", None)

    if model_type in ["resnet50", "resnet18"] or hasattr(model, "layer4"):
        return model.layer4[-1]
    elif model_type == "efficientnet" or hasattr(model, "features"):
        return model.features[-1]
    elif model_type == "xception" or hasattr(model, "exit_flow"):
        return model.exit_flow[2]
    else:
        # Generic fallback: search for last Conv2d layer
        for module in reversed(list(model.modules())):
            if isinstance(module, nn.Conv2d):
                return module
        raise ValueError("Could not find suitable conv layer for Grad-CAM.")


if __name__ == "__main__":
    for name in ["resnet50", "efficientnet", "xception"]:
        m = build_model(name, freeze_backbone=True, pretrained=False)
        m = unfreeze_last_block(m)
        x = torch.randn(2, 3, 224, 224)
        out = m(x)
        target = get_target_gradcam_layer(m)
        print(f"Model: {name:12s} | Output shape: {out.shape} | GradCAM Target: {target.__class__.__name__}")
