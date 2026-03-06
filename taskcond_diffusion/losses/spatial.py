"""
taskcond_diffusion.losses.spatial
===================================
Spatial-domain loss functions for diffusion training.

Provides pixel-wise losses applied to predicted vs. ground-truth images
(or noise fields) before the frequency and perceptual terms are added.

References
----------
- DDPM (Ho et al., NeurIPS 2020): simple MSE noise prediction loss.
  arXiv:2006.11239
- Charbonnier (1994): robust smoothed-L1 reconstruction loss used in
  many restoration works. ``sqrt(x^2 + eps^2)``
- Palette (Saharia et al., SIGGRAPH 2022): L1/L2 pixel loss backbone.
  arXiv:2111.05826

Public API::

    from taskcond_diffusion.losses.spatial import MSELoss, CharbonnierLoss

Example
-------
>>> mse = MSELoss()
>>> mse(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)).shape
torch.Size([])
>>> char = CharbonnierLoss(eps=1e-3)
>>> char(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)).shape
torch.Size([])
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSELoss(nn.Module):
    """Mean-squared-error noise prediction loss.

    Thin wrapper around ``F.mse_loss`` with a ``reduction`` option so
    it conforms to the same calling convention as other loss modules in
    this package (``loss(pred, target) → scalar``).

    Parameters
    ----------
    reduction : str
        ``"mean"`` (default) or ``"sum"``.

    Example
    -------
    >>> loss = MSELoss()
    >>> loss(torch.zeros(2, 3, 64, 64), torch.ones(2, 3, 64, 64))
    tensor(1.)
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got '{reduction}'")
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute MSE between *pred* and *target*.

        Parameters
        ----------
        pred : torch.Tensor
            Model output, any shape ``(B, ...)``.
        target : torch.Tensor
            Ground truth, same shape as *pred*.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        return F.mse_loss(pred, target, reduction=self.reduction)

    def __repr__(self) -> str:
        return f"MSELoss(reduction='{self.reduction}')"


class CharbonnierLoss(nn.Module):
    """Charbonnier (smooth L1) loss: ``mean(sqrt((pred - target)^2 + eps^2))``.

    More robust to outliers than MSE; widely used in image restoration
    (e.g., EDSR, Restormer, PromptIR).

    Parameters
    ----------
    eps : float
        Smoothing constant (default ``1e-3``). Larger → smoother near zero.
    reduction : str
        ``"mean"`` (default) or ``"sum"``.

    Example
    -------
    >>> loss = CharbonnierLoss(eps=1e-3)
    >>> loss(torch.zeros(2, 3, 64, 64), torch.zeros(2, 3, 64, 64))
    tensor(0.0010)
    """

    def __init__(self, eps: float = 1e-3, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum"):
            raise ValueError(f"reduction must be 'mean' or 'sum', got '{reduction}'")
        self.eps = float(eps)
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Charbonnier loss.

        Parameters
        ----------
        pred : torch.Tensor
            Model output, any shape ``(B, ...)``.
        target : torch.Tensor
            Ground truth, same shape as *pred*.

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        diff = pred - target
        loss = torch.sqrt(diff * diff + self.eps ** 2)
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()

    def __repr__(self) -> str:
        return f"CharbonnierLoss(eps={self.eps}, reduction='{self.reduction}')"
