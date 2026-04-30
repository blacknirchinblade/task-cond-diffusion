"""Confidence head for adaptive diffusion step estimation.

Extension 1: Lightweight network that evaluates the quality of intermediate
samples during reverse diffusion. When confidence exceeds a threshold,
sampling stops early to reduce computation.

Reference:
    - Progressive distillation (Salimans & Ho, ICLR 2022) for early stopping
    - Palette limitation: fixed 1000 steps regardless of sample difficulty
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ConfidenceHead(nn.Module):
    """Predicts reconstruction confidence from intermediate diffusion features.

    Takes the concatenation of the current sample and the conditioning image,
    and outputs a scalar confidence score in [0, 1] per batch element.

    Architecture::

        Conv3x3 -> GroupNorm -> SiLU -> Conv3x3 -> AdaptiveAvgPool2d ->
        Flatten -> Linear -> ReLU -> Linear -> Sigmoid

    Args:
        in_channels: Number of input channels (typically 6 = 3 sample + 3 condition).
        hidden_dim: Hidden dimension of the FC layers.
    """

    def __init__(self, in_channels: int = 6, hidden_dim: int = 256) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim // 4, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim // 4),
            nn.SiLU(),
            nn.Conv2d(hidden_dim // 4, hidden_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(num_groups=16, num_channels=hidden_dim // 2),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        """Predict reconstruction confidence.

        Args:
            x: Current sample estimate, shape ``(B, 3, H, W)``.
            condition: Conditioning image, shape ``(B, 3, H, W)``.

        Returns:
            Confidence scores of shape ``(B, 1)`` in ``[0, 1]``.
        """
        combined = torch.cat([x, condition], dim=1)
        features = self.feature_extractor(combined)
        return self.classifier(features)
