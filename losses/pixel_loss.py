"""Pixel-space loss functions for diffusion model training.

Provides L1 and L2 (MSE) loss wrappers with a factory function for
config-driven loss selection, following the Palette training setup.

Reference:
    - Palette (Saharia et al., SIGGRAPH 2022): uses L1/L2 pixel loss
    - DDPM (Ho et al., NeurIPS 2020): MSE loss for noise prediction
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class L1PixelLoss(nn.Module):
    """L1 (Mean Absolute Error) pixel loss.

    Computes the mean absolute difference between predicted and target tensors.
    """

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute L1 loss.

        Args:
            predicted: Model prediction, shape ``(B, C, H, W)``.
            target: Ground truth, shape ``(B, C, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        return torch.mean(torch.abs(predicted - target))


class L2PixelLoss(nn.Module):
    """L2 (Mean Squared Error) pixel loss.

    Computes the mean squared difference between predicted and target tensors.
    """

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute L2 loss.

        Args:
            predicted: Model prediction, shape ``(B, C, H, W)``.
            target: Ground truth, shape ``(B, C, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        return torch.mean((predicted - target) ** 2)


class CharbonnierLoss(nn.Module):
    """Charbonnier loss (smooth L1 variant).

    Also known as pseudo-Huber loss. More robust to outliers than L2
    while being smoother than L1 at zero.

    Loss = sqrt((pred - target)^2 + eps^2)

    Reference:
        - Used in many image restoration works for better gradient behavior
    """

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute Charbonnier loss.

        Args:
            predicted: Model prediction, shape ``(B, C, H, W)``.
            target: Ground truth, shape ``(B, C, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        diff = predicted - target
        return torch.mean(torch.sqrt(diff ** 2 + self.eps ** 2))


def create_pixel_loss(name: str, eps: float = 1e-3) -> nn.Module:
    """Factory function for pixel loss selection.

    Args:
        name: Loss type, ``"l1"``, ``"l2"``, or ``"charbonnier"``.
        eps: Epsilon for Charbonnier loss (ignored for L1/L2).

    Returns:
        Loss module instance.

    Raises:
        ValueError: If name is not recognized.
    """
    name = name.lower()
    if name == "l1":
        return L1PixelLoss()
    elif name == "l2":
        return L2PixelLoss()
    elif name == "charbonnier":
        return CharbonnierLoss(eps=eps)
    else:
        raise ValueError(f"Unknown pixel loss '{name}'. Available: l1, l2, charbonnier")
