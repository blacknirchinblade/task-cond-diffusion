"""Confidence head loss for adaptive diffusion sampling.

Extension 1: Trains the confidence head to predict reconstruction quality,
enabling early stopping during inference when confidence exceeds a threshold.

Reference:
    - Progressive Distillation (Salimans & Ho, ICLR 2022)
    - Quality-aware diffusion (implicit early stopping mechanisms)
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ConfidenceLoss(nn.Module):
    """Loss for training the confidence head to predict sample quality.

    The confidence head should output high confidence when the current sample
    is close to the ground truth (clean image) and low confidence when it's
    far away. This enables adaptive early stopping during inference.

    Two training modes:
    1. Regression: Directly regress PSNR or SSIM-based quality score.
    2. Binary: Classify whether the sample is "good enough" (above threshold).

    Args:
        mode: Training mode, "regression" or "binary".
        quality_metric: Metric to use for supervision, "psnr" or "mse".
        quality_threshold: For binary mode, threshold to separate good/bad.
    """

    def __init__(
        self,
        mode: str = "regression",
        quality_metric: str = "mse",
        quality_threshold: float = 0.1,
    ) -> None:
        super().__init__()
        self.mode = mode.lower()
        self.quality_metric = quality_metric.lower()
        self.quality_threshold = quality_threshold

        if self.mode == "binary":
            self.criterion = nn.BCELoss()
        else:
            self.criterion = nn.MSELoss()

    def _compute_quality_score(
        self,
        predicted: Tensor,
        target: Tensor,
    ) -> Tensor:
        """Compute per-sample quality score.

        Args:
            predicted: Current sample estimate, shape (B, C, H, W).
            target: Ground truth clean image, shape (B, C, H, W).

        Returns:
            Quality scores, shape (B,) in [0, 1].
        """
        batch_size = predicted.shape[0]

        if self.quality_metric == "psnr":
            # Compute per-sample PSNR and normalize to [0, 1]
            mse = torch.mean((predicted - target) ** 2, dim=[1, 2, 3])
            psnr = 10.0 * torch.log10(4.0 / (mse + 1e-10))  # data_range=2 for [-1,1]
            # Normalize PSNR: 0dB -> 0, 40dB -> 1
            quality = torch.clamp(psnr / 40.0, 0.0, 1.0)
        else:
            # MSE-based: lower MSE = higher quality
            mse = torch.mean((predicted - target) ** 2, dim=[1, 2, 3])
            # Convert MSE to quality score (inverse relationship)
            # MSE of 0 -> quality 1, MSE of 0.5 -> quality ~0.37
            quality = torch.exp(-mse * 2.0)

        return quality

    def forward(
        self,
        confidence_pred: Tensor,
        current_sample: Tensor,
        target: Tensor,
    ) -> dict[str, Tensor]:
        """Compute confidence head loss.

        Args:
            confidence_pred: Confidence head output, shape (B, 1) in [0, 1].
            current_sample: Current denoised sample estimate, shape (B, C, H, W).
            target: Ground truth clean image, shape (B, C, H, W).

        Returns:
            Dictionary with "confidence_loss" and optionally "quality_target".
        """
        quality_score = self._compute_quality_score(current_sample, target)
        quality_score = quality_score.view(-1, 1)  # Shape (B, 1)

        if self.mode == "binary":
            # Binary classification: is sample "good enough"?
            quality_label = (quality_score > self.quality_threshold).float()
            loss = self.criterion(confidence_pred, quality_label)
        else:
            # Regression: predict actual quality score
            loss = self.criterion(confidence_pred, quality_score)

        return {
            "confidence_loss": loss,
            "quality_target": quality_score.mean(),
        }


class AdaptiveConfidenceLoss(nn.Module):
    """Extended confidence loss with timestep-aware supervision.

    Teaches the confidence head that samples at later timesteps (smaller t)
    should generally have higher confidence than earlier timesteps (larger t).

    Args:
        base_mode: Base training mode ("regression" or "binary").
        timestep_weight: Weight for timestep-consistency regularization.
    """

    def __init__(
        self,
        base_mode: str = "regression",
        timestep_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.base_loss = ConfidenceLoss(mode=base_mode)
        self.timestep_weight = timestep_weight

    def forward(
        self,
        confidence_pred: Tensor,
        current_sample: Tensor,
        target: Tensor,
        timestep: Tensor,
        num_timesteps: int = 1000,
    ) -> dict[str, Tensor]:
        """Compute adaptive confidence loss with timestep awareness.

        Args:
            confidence_pred: Confidence head output, shape (B, 1).
            current_sample: Current sample estimate, shape (B, C, H, W).
            target: Ground truth, shape (B, C, H, W).
            timestep: Current diffusion timestep, shape (B,).
            num_timesteps: Total number of diffusion timesteps.

        Returns:
            Dictionary with loss components.
        """
        # Base confidence loss
        losses = self.base_loss(confidence_pred, current_sample, target)

        # Timestep consistency: confidence should correlate with progress
        # Normalize timestep to [0, 1] where 0 = final step (high confidence)
        normalized_t = timestep.float() / num_timesteps
        normalized_t = normalized_t.view(-1, 1)

        # Expected confidence based on timestep (inverse relationship)
        # At t=0 (final), expected ~1.0; at t=T (start), expected ~0.0
        expected_confidence = 1.0 - normalized_t

        # Soft regularization: confidence should roughly follow progress
        timestep_loss = torch.mean((confidence_pred - expected_confidence) ** 2)

        losses["timestep_loss"] = timestep_loss * self.timestep_weight
        losses["confidence_loss"] = losses["confidence_loss"] + losses["timestep_loss"]

        return losses
