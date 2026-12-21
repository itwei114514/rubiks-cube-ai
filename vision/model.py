"""Custom CheckerLatticeNet for recognizing one 3x3 cube face."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class CheckerBlock(nn.Module):
    """Depthwise residual block designed for colored sticker regions."""

    def __init__(self, channels: int, expansion: int = 2, drop_path: float = 0.0):
        super().__init__()
        hidden = channels * expansion
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.norm1 = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.norm2 = nn.BatchNorm2d(hidden)
        self.project = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.norm3 = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.norm1(self.depthwise(x)))
        x = self.act(self.norm2(self.expand(x)))
        x = self.norm3(self.project(x))
        if self.training and self.drop_path > 0:
            keep = 1.0 - self.drop_path
            mask = torch.empty((x.shape[0], 1, 1, 1), device=x.device, dtype=x.dtype)
            mask.bernoulli_(keep).div_(keep)
            x = x * mask
        return self.act(residual + x)


class NineCellAttention(nn.Module):
    """Learn nine soft spatial masks with a 3x3 positional prior."""

    def __init__(self, channels: int, feature_size: int = 16):
        super().__init__()
        self.mask_conv = nn.Conv2d(channels, 9, kernel_size=1)
        self.position_logits = nn.Parameter(torch.zeros(1, 9, feature_size, feature_size))
        self.cell_embedding = nn.Parameter(torch.zeros(1, 9, channels))
        self._make_prior(feature_size)

    def _make_prior(self, size: int) -> None:
        yy, xx = torch.meshgrid(
            torch.arange(size, dtype=torch.float32),
            torch.arange(size, dtype=torch.float32),
            indexing="ij",
        )
        centers = torch.tensor(
            [
                ((2 * col + 1) * size / 6.0 - 0.5, (2 * row + 1) * size / 6.0 - 0.5)
                for row in range(3)
                for col in range(3)
            ],
            dtype=torch.float32,
        )
        prior = []
        sigma = max(1.0, size / 9.0)
        for cx, cy in centers:
            prior.append(torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2)))
        prior = torch.stack(prior, dim=0)[None]
        self.register_buffer("prior", prior)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = feature.shape
        logits = self.mask_conv(feature) + self.position_logits + self.prior * 2.0
        masks = F.softmax(logits.flatten(2), dim=-1)
        cells = torch.einsum("bcq,bnq->bnc", feature.flatten(2), masks)
        return cells + self.cell_embedding


class CheckerLatticeNet(nn.Module):
    """Four-stage CheckerBlock backbone with nine-cell and lighting heads.

    Input:  [B, 3, 128, 128]
    Output: [B, 9, 6] color logits in row-major face order.
    """

    def __init__(self, num_colors: int = 6, dropout: float = 0.20):
        super().__init__()
        self.stem = nn.Sequential(
            ConvNormAct(3, 32, stride=2),  # 64
            ConvNormAct(32, 48, stride=1),
        )

        self.stage1 = nn.Sequential(CheckerBlock(48, drop_path=0.00))
        self.down2 = ConvNormAct(48, 96, stride=2)  # 32
        self.stage2 = nn.Sequential(
            CheckerBlock(96, drop_path=0.02),
            CheckerBlock(96, drop_path=0.02),
        )
        self.down3 = ConvNormAct(96, 144, stride=2)  # 16
        self.stage3 = nn.Sequential(
            CheckerBlock(144, drop_path=0.04),
            CheckerBlock(144, drop_path=0.04),
            CheckerBlock(144, drop_path=0.04),
        )
        self.down4 = ConvNormAct(144, 192, stride=2)  # 8
        self.stage4 = nn.Sequential(
            CheckerBlock(192, drop_path=0.06),
            CheckerBlock(192, drop_path=0.06),
            CheckerBlock(192, drop_path=0.06),
        )

        self.cell_attention = NineCellAttention(144, feature_size=16)
        self.lighting_mlp = nn.Sequential(
            nn.Linear(192, 288),
            nn.SiLU(inplace=True),
            nn.Linear(288, 288),
        )
        self.cell_norm = nn.LayerNorm(144)
        self.shared_color_head = nn.Sequential(
            nn.Linear(144, 72),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(72, num_colors),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.down2(x)
        x = self.stage2(x)
        x = self.down3(x)
        cell_features = self.stage3(x)
        x = self.down4(cell_features)
        global_features = self.stage4(x).mean(dim=(2, 3))

        cells = self.cell_attention(cell_features)
        film = self.lighting_mlp(global_features).view(-1, 2, 144)
        scale, shift = film[:, 0], film[:, 1]
        cells = cells * (1.0 + scale[:, None, :]) + shift[:, None, :]
        cells = self.cell_norm(cells)
        return self.shared_color_head(cells)

    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_model(num_colors: int = 6, dropout: float = 0.20) -> CheckerLatticeNet:
    return CheckerLatticeNet(num_colors=num_colors, dropout=dropout)

