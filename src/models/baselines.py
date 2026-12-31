import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int = 22,
        n_samples: int = 480,
        n_classes: int = 2,
        f1: int = 8,
        d_mult: int = 2,
        f2: int = 16,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, 65), padding=(0, 32), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f1 * d_mult, kernel_size=(n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f1 * d_mult),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(f1 * d_mult, f1 * d_mult, kernel_size=(1, 17), padding=(0, 8), groups=f1 * d_mult, bias=False),
            nn.Conv2d(f1 * d_mult, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat_dim = self.block2(self.block1(dummy)).flatten(1).shape[1]
        self.classifier = nn.Linear(feat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block2(self.block1(x.unsqueeze(1)))
        return self.classifier(h.flatten(1))


class ShallowConvNet(nn.Module):
    def __init__(
        self,
        n_channels: int = 22,
        n_samples: int = 480,
        n_classes: int = 2,
        n_filters: int = 40,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.temporal = nn.Conv2d(1, n_filters, kernel_size=(1, 25), bias=False)
        self.spatial = nn.Conv2d(n_filters, n_filters, kernel_size=(n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d(kernel_size=(1, 75), stride=(1, 15))
        self.drop = nn.Dropout(dropout)
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            feat = self._extract(dummy)
            feat_dim = feat.flatten(1).shape[1]
        self.classifier = nn.Linear(feat_dim, n_classes)

    def _extract(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.spatial(self.temporal(x)))
        h = h.pow(2)
        h = self.pool(h)
        return self.drop(torch.log(torch.clamp(h, min=1e-6)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._extract(x.unsqueeze(1)).flatten(1))
