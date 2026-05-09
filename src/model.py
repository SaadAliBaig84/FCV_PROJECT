import torch
import torch.nn as nn
from torchvision.models.video import r3d_18, R3D_18_Weights


def get_model(num_classes=101, pretrained=True, freeze_backbone=False):
    weights = R3D_18_Weights.DEFAULT if pretrained else None
    model = r3d_18(weights=weights)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if 'fc' not in name:
                param.requires_grad = False

    # Replace final FC layer for UCF-101
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


if __name__ == '__main__':
    model = get_model(num_classes=101)
    x = torch.randn(2, 3, 16, 112, 112)  # (B, C, T, H, W)
    out = model(x)
    print(f"Output shape: {out.shape}")  # should be (2, 101)