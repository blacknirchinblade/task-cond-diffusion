"""Combined loss function aggregating spatial, frequency, perceptual, and confidence terms.

Provides a unified loss module that weights and combines multiple loss
components as specified in the config. All weights are configurable.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from omegaconf import DictConfig

from losses.pixel_loss import create_pixel_loss
from losses.frequency_loss import FFTLoss, FocalFrequencyLoss


class CombinedLoss(nn.Module):
    """Weighted combination of spatial, frequency, perceptual, and confidence losses.

    The total loss is computed as::

        L = w_spatial * L_spatial + w_freq * L_frequency + w_perc * L_perceptual + w_conf * L_confidence

    Each component can be individually enabled or disabled via config.

    Args:
        config: OmegaConf config containing the ``loss`` section.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        loss_cfg = config.loss

        # Spatial loss (always enabled)
        self.spatial_weight: float = loss_cfg.spatial.weight
        self.spatial_loss = create_pixel_loss(loss_cfg.spatial.name)

        # Frequency loss
        self.freq_enabled: bool = loss_cfg.frequency.get("enabled", False)
        self.freq_weight: float = loss_cfg.frequency.get("weight", 0.1)
        if self.freq_enabled:
            freq_type = loss_cfg.frequency.get("type", "fft_l1")
            eps = loss_cfg.frequency.get("eps", 1e-8)
            if freq_type == "focal_frequency" or freq_type == "ffl":
                log_matrix = loss_cfg.frequency.get("log_matrix", False)
                alpha = loss_cfg.frequency.get("ffl_alpha", 1.0)
                self.freq_loss = FocalFrequencyLoss(alpha=alpha, eps=eps, log_matrix=log_matrix)
            else:
                self.freq_loss = FFTLoss(loss_type=freq_type, eps=eps)

        # Perceptual loss (lazy import to avoid loading VGG when not needed)
        self.perc_enabled: bool = loss_cfg.perceptual.get("enabled", False)
        self.perc_weight: float = loss_cfg.perceptual.get("weight", 0.01)
        self._perc_loss: Optional[nn.Module] = None
        if self.perc_enabled:
            self._init_perceptual_loss(loss_cfg.perceptual)

        # Confidence loss
        self.conf_enabled: bool = loss_cfg.confidence.get("enabled", False)
        self.conf_weight: float = loss_cfg.confidence.get("weight", 0.01)
        self._conf_loss: Optional[nn.Module] = None
        if self.conf_enabled:
            self._init_confidence_loss(loss_cfg.confidence)

    def _init_perceptual_loss(self, perc_cfg: DictConfig) -> None:
        """Initialize perceptual loss module."""
        from losses.perceptual_loss import VGGPerceptualLoss

        layers = list(perc_cfg.get("layers", ["relu2_2", "relu3_3", "relu4_3"]))
        loss_type = perc_cfg.get("loss_type", "l1")
        normalize_input = perc_cfg.get("normalize_input", True)

        self._perc_loss = VGGPerceptualLoss(
            layers=layers,
            loss_type=loss_type,
            normalize_input=normalize_input,
        )

    def _init_confidence_loss(self, conf_cfg: DictConfig) -> None:
        """Initialize confidence loss module."""
        from losses.confidence_loss import ConfidenceLoss

        mode = conf_cfg.get("mode", "regression")
        quality_metric = conf_cfg.get("quality_metric", "mse")
        quality_threshold = conf_cfg.get("quality_threshold", 0.1)

        self._conf_loss = ConfidenceLoss(
            mode=mode,
            quality_metric=quality_metric,
            quality_threshold=quality_threshold,
        )

    def forward(
        self,
        predicted: Tensor,
        target: Tensor,
        confidence_pred: Optional[Tensor] = None,
        current_sample: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Compute all enabled loss components and return them with the total.

        Args:
            predicted: Model prediction (noise or clean image), shape ``(B, C, H, W)``.
            target: Ground truth, shape ``(B, C, H, W)``.
            confidence_pred: Optional confidence head output for confidence loss.
            current_sample: Optional current sample estimate for confidence loss.

        Returns:
            Dictionary with keys ``"total"``, ``"spatial"``, and optionally
            ``"frequency"``, ``"perceptual"``, ``"confidence"``.
        """
        losses: dict[str, Tensor] = {}

        # Spatial loss
        spatial = self.spatial_loss(predicted, target)
        losses["spatial"] = spatial
        total = self.spatial_weight * spatial

        # Frequency loss
        if self.freq_enabled:
            freq = self.freq_loss(predicted, target)
            losses["frequency"] = freq
            total = total + self.freq_weight * freq

        # Perceptual loss
        if self.perc_enabled and self._perc_loss is not None:
            perc = self._perc_loss(predicted, target)
            losses["perceptual"] = perc
            total = total + self.perc_weight * perc

        # Confidence loss
        if (
            self.conf_enabled
            and self._conf_loss is not None
            and confidence_pred is not None
            and current_sample is not None
        ):
            conf_out = self._conf_loss(confidence_pred, current_sample, target)
            losses["confidence"] = conf_out["confidence_loss"]
            total = total + self.conf_weight * conf_out["confidence_loss"]

        losses["total"] = total
        return losses


def build_loss(config: DictConfig) -> CombinedLoss:
    """Factory function to build loss from config.
    
    Args:
        config: Configuration containing loss section.
        
    Returns:
        Configured CombinedLoss instance.
    """
    return CombinedLoss(config)
