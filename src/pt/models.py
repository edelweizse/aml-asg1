import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import NUM_CLASSES


class SimpleCNN(nn.Module):
    """Baseline 3-block CNN (mirrors B2 NumPy CNN)."""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class SpatialTransformer(nn.Module):
    """Learnable 2D affine Spatial Transformer to rectify tilted/off-centre signs."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(in_channels, 24, 5, padding=2),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 36, 3, padding=1),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(36, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(2),
        )
        self.fc_hidden = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 4, 48),
            nn.ReLU(inplace=True),
        )
        self.fc_out = nn.Linear(48, 6)
        nn.init.zeros_(self.fc_out.weight)
        with torch.no_grad():
            self.fc_out.bias.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        theta = self.fc_out(self.fc_hidden(self.localization(x))).view(-1, 2, 3)
        grid = F.affine_grid(theta, list(x.size()), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class ConvBNReLU(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class STNMultiScaleNet(nn.Module):
    """Spatial Transformer + VGG-style SE blocks + multi-scale pooled features."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        use_stn: bool = True,
        use_se: bool = True,
        width: int = 64,
        dropout_p: float = 0.3,
    ) -> None:
        super().__init__()
        self.stn: nn.Module = SpatialTransformer(3) if use_stn else nn.Identity()
        self.s1 = nn.Sequential(
            ConvBNReLU(3, width),
            ConvBNReLU(width, width),
            SEBlock(width) if use_se else nn.Identity(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.05),
        )
        self.s2 = nn.Sequential(
            ConvBNReLU(width, width * 2),
            ConvBNReLU(width * 2, width * 2),
            SEBlock(width * 2) if use_se else nn.Identity(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
        )
        self.s3 = nn.Sequential(
            ConvBNReLU(width * 2, width * 4),
            ConvBNReLU(width * 4, width * 4),
            SEBlock(width * 4) if use_se else nn.Identity(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        self.s4 = nn.Sequential(
            ConvBNReLU(width * 4, width * 4),
            SEBlock(width * 4) if use_se else nn.Identity(),
        )
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        feat_dim = width * 2 + width * 4 * 2
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(feat_dim, 384),
            nn.BatchNorm1d(384),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p * 0.5),
            nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stn(x)
        h1 = self.s1(x)
        h2 = self.s2(h1)
        h3 = self.s3(h2)
        h4 = self.s4(h3)
        feat = torch.cat(
            [
                self.avg(h2).flatten(1),
                self.avg(h4).flatten(1),
                self.max(h4).flatten(1),
            ],
            dim=1,
        )
        return self.head(feat)


class ResidualBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, use_se: bool = True, dropout_p: float = 0.0
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.drop: nn.Module = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.se: nn.Module = SEBlock(out_channels) if use_se else nn.Identity()
        self.shortcut: nn.Module = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm2d(out_channels))
            if (stride != 1 or in_channels != out_channels)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(F.relu(self.bn1(self.conv1(x)), inplace=True))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.shortcut(x), inplace=True)


class GTSRBResNet(nn.Module):
    """32x32-native ResNet with Spatial Transformer + SE attention."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        use_stn: bool = True,
        use_se: bool = True,
        base_width: int = 48,
        dropout_p: float = 0.25,
    ) -> None:
        super().__init__()
        w = base_width
        self.stn: nn.Module = SpatialTransformer(3) if use_stn else nn.Identity()
        self.stem = ConvBNReLU(3, w)
        self.stage1 = nn.Sequential(
            ResidualBlock(w, w, 1, use_se),
            ResidualBlock(w, w, 1, use_se),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(w, w * 2, 2, use_se, 0.05),
            ResidualBlock(w * 2, w * 2, 1, use_se, 0.05),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(w * 2, w * 4, 2, use_se, 0.1),
            ResidualBlock(w * 4, w * 4, 1, use_se, 0.1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.maxpool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout_p),
            nn.Linear(w * 2 + w * 4 * 2, w * 4),
            nn.BatchNorm1d(w * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p * 0.5),
            nn.Linear(w * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stn(x)
        h1 = self.stage1(self.stem(x))
        h2 = self.stage2(h1)
        h3 = self.stage3(h2)
        feat = torch.cat(
            [
                self.pool(h2).flatten(1),
                self.pool(h3).flatten(1),
                self.maxpool(h3).flatten(1),
            ],
            dim=1,
        )
        return self.head(feat)
