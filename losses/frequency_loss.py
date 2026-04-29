"""Frequency-domain loss for preserving high-frequency details.

Extension 2: Computes the FFT of predicted and target images and penalizes
differences in the frequency domain, encouraging sharper edges and textures.

Reference:
    - Focal Frequency Loss (Jiang et al., ICCV 2021)
    - Palette limitation: L1/L2 pixel loss tends to produce blurry outputs
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FFTLoss(nn.Module):
    """Frequency-domain loss using 2D Fast Fourier Transform.

    Computes the FFT magnitude spectrum of both predicted and target images,
    then measures the L1 or L2 distance between them.

    Args:
        loss_type: Distance metric on FFT magnitudes, ``"fft_l1"`` or ``"fft_l2"``.
        eps: Small constant for numerical stability.
    """

    def __init__(self, loss_type: str = "fft_l1", eps: float = 1e-8) -> None:
        super().__init__()
        self.loss_type = loss_type
        self.eps = eps

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute frequency-domain loss.

        Args:
            predicted: Model output, shape ``(B, C, H, W)``.
            target: Ground truth, shape ``(B, C, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        # Ensure inputs are contiguous for FFT
        predicted = predicted.contiguous()
        target = target.contiguous()

        pred_fft = torch.fft.rfft2(predicted, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")

        # Compute magnitude with numerical stability
        pred_mag = torch.sqrt(pred_fft.real ** 2 + pred_fft.imag ** 2 + self.eps)
        target_mag = torch.sqrt(target_fft.real ** 2 + target_fft.imag ** 2 + self.eps)

        if self.loss_type == "fft_l1":
            return torch.mean(torch.abs(pred_mag - target_mag))
        return torch.mean((pred_mag - target_mag) ** 2)


class FocalFrequencyLoss(nn.Module):
    """Focal Frequency Loss from Jiang et al. (ICCV 2021).

    Applies a frequency-dependent weight that emphasizes hard-to-reconstruct
    frequency components, focusing the loss on the most challenging spectral
    regions.

    Args:
        alpha: Focal weight exponent controlling emphasis on hard frequencies.
        eps: Small constant for numerical stability.
        log_matrix: If True, use log-scaled frequency matrix for better stability.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        eps: float = 1e-8,
        log_matrix: bool = False,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.log_matrix = log_matrix

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute focal frequency loss.

        Args:
            predicted: Model output, shape ``(B, C, H, W)``.
            target: Ground truth, shape ``(B, C, H, W)``.

        Returns:
            Scalar loss tensor.
        """
        # Ensure inputs are contiguous for FFT
        predicted = predicted.contiguous()
        target = target.contiguous()

        pred_fft = torch.fft.rfft2(predicted, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")

        # Compute complex distance with numerical stability
        diff_real = pred_fft.real - target_fft.real
        diff_imag = pred_fft.imag - target_fft.imag
        freq_distance = torch.sqrt(diff_real ** 2 + diff_imag ** 2 + self.eps)

        # Optional log scaling for very large frequency differences
        if self.log_matrix:
            freq_distance = torch.log1p(freq_distance)

        # Compute focal weight with stability
        weight = freq_distance.detach() ** self.alpha
        weight_mean = weight.mean()
        weight = weight / (weight_mean + self.eps)

        # Clamp weights to prevent explosion
        weight = torch.clamp(weight, min=0.0, max=10.0)

        return torch.mean(weight * freq_distance)
