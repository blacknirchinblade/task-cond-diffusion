"""
taskcond_diffusion.losses.frequency
======================================
Focal Frequency Loss (FFL) for restoring high-frequency details.

Operates in the 2-D DFT domain.  Each frequency component is weighted
by how difficult it is for the model: components with large prediction
errors receive higher weight in the next step (self-paced curriculum in
frequency space).

The implementation follows the official paper and the original PyTorch
reference code (github.com/EndlessSora/focal-frequency-loss).

References
----------
- Jiang et al., "Focal Frequency Loss for Image Reconstruction and
  Synthesis", ICCV 2021. arXiv:2012.12821

Public API::

    from taskcond_diffusion.losses.frequency import FocalFrequencyLoss

Example
-------
>>> ffl = FocalFrequencyLoss(loss_weight=1.0, alpha=1.0)
>>> ffl(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)).shape
torch.Size([])
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FocalFrequencyLoss(nn.Module):
    """Focal Frequency Loss (Jiang et al., ICCV 2021).

    Computes per-frequency MSE in the DFT domain and re-weights each
    frequency according to a learnable ``weight_matrix`` that is updated
    every batch based on the current prediction error.  High-error
    frequencies are up-weighted, forcing the model to focus on the
    hardest-to-recover spatial frequencies.

    Parameters
    ----------
    loss_weight : float
        Global scale factor for the loss term (default ``1.0``).
    alpha : float
        Focal factor — higher values increase the penalty for hard
        frequencies (default ``1.0``).
    patch_factor : int
        Divide each image into ``patch_factor × patch_factor`` sub-patches
        before computing FFT (default ``1`` = full image).
    ave_spectrum : bool
        If True, average the frequency spectrum over the batch before
        computing weights (default ``False``).
    log_matrix : bool
        Apply ``log`` to the intermediate weight matrix for numerical
        stability on large images (default ``False``).
    batch_matrix : bool
        Compute frequency weights per batch instead of per image
        (default ``False``).

    Example
    -------
    >>> ffl = FocalFrequencyLoss(loss_weight=1.0, alpha=1.0)
    >>> pred   = torch.randn(4, 3, 64, 64)
    >>> target = torch.randn(4, 3, 64, 64)
    >>> loss = ffl(pred, target)
    >>> loss.ndim == 0
    True
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        alpha: float = 1.0,
        patch_factor: int = 1,
        ave_spectrum: bool = False,
        log_matrix: bool = False,
        batch_matrix: bool = False,
    ) -> None:
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.alpha = float(alpha)
        self.patch_factor = int(patch_factor)
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.batch_matrix = batch_matrix

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_freq(tensor: torch.Tensor) -> torch.Tensor:
        """Return 2-D DFT of *tensor* as a real-valued ``(..., H, W, 2)``
        tensor where the last dim holds [real, imag]."""
        # torch.fft.fft2 returns complex; view as real stacked on last dim
        freq = torch.fft.fft2(tensor, norm="ortho")
        return torch.stack([freq.real, freq.imag], dim=-1)

    def _weight_matrix(
        self, pred_freq: torch.Tensor, target_freq: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-frequency focal weight matrix.

        Parameters
        ----------
        pred_freq, target_freq : torch.Tensor
            Shape ``(B, C, H, W, 2)``.

        Returns
        -------
        torch.Tensor
            Weight matrix, shape ``(B, C, H, W, 2)`` or ``(1, 1, H, W, 2)``
            depending on ``batch_matrix``.
        """
        matrix_tmp = (pred_freq - target_freq) ** 2
        matrix_tmp = matrix_tmp.sum(dim=-1, keepdim=True)   # (B, C, H, W, 1)
        matrix_tmp = matrix_tmp.repeat(1, 1, 1, 1, 2)        # (B, C, H, W, 2)

        if self.ave_spectrum:
            matrix_tmp = matrix_tmp.mean(dim=0, keepdim=True)

        if self.log_matrix:
            matrix_tmp = torch.log(matrix_tmp + 1.0)

        if self.batch_matrix:
            matrix_tmp = matrix_tmp.mean(dim=0, keepdim=True)

        # Normalise so weights sum to 1 (avoid degenerate all-zero case)
        norm = matrix_tmp.sum() + 1e-8
        matrix_tmp = matrix_tmp / norm

        return (matrix_tmp ** self.alpha).detach()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Focal Frequency Loss.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted image/noise, shape ``(B, C, H, W)``.
        target : torch.Tensor
            Ground-truth image/noise, same shape.

        Returns
        -------
        torch.Tensor
            Scalar loss value (frequency MSE weighted by focal weights).
        """
        B, C, H, W = pred.shape
        p = self.patch_factor

        if H % p != 0 or W % p != 0:
            raise ValueError(
                f"Image size ({H}×{W}) must be divisible by "
                f"patch_factor={p} for FocalFrequencyLoss."
            )

        # Split into patches
        ph, pw = H // p, W // p
        pred_patches = pred.view(B, C, p, ph, p, pw).permute(0, 2, 4, 1, 3, 5)
        pred_patches = pred_patches.reshape(B * p * p, C, ph, pw)
        target_patches = target.view(B, C, p, ph, p, pw).permute(0, 2, 4, 1, 3, 5)
        target_patches = target_patches.reshape(B * p * p, C, ph, pw)

        pred_freq = self._to_freq(pred_patches)       # (B*p*p, C, ph, pw, 2)
        target_freq = self._to_freq(target_patches)

        weight = self._weight_matrix(pred_freq, target_freq)

        loss = weight * (pred_freq - target_freq) ** 2
        return self.loss_weight * loss.sum() / (B * C * ph * pw)

    def __repr__(self) -> str:
        return (
            f"FocalFrequencyLoss("
            f"weight={self.loss_weight}, alpha={self.alpha}, "
            f"patch_factor={self.patch_factor})"
        )
