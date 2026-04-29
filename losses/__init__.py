"""Loss functions for diffusion model training."""

from losses.pixel_loss import L1PixelLoss, L2PixelLoss, CharbonnierLoss, create_pixel_loss
from losses.frequency_loss import FFTLoss, FocalFrequencyLoss
from losses.combined_loss import CombinedLoss, build_loss
from losses.perceptual_loss import VGGPerceptualLoss, create_perceptual_loss
from losses.confidence_loss import ConfidenceLoss, AdaptiveConfidenceLoss

# Aliases for backward compatibility with tests
MSELoss = L2PixelLoss
PerceptualLoss = VGGPerceptualLoss

__all__ = [
    "L1PixelLoss",
    "L2PixelLoss",
    "CharbonnierLoss",
    "create_pixel_loss",
    "FFTLoss",
    "FocalFrequencyLoss",
    "CombinedLoss",
    "VGGPerceptualLoss",
    "create_perceptual_loss",
    "ConfidenceLoss",
    "AdaptiveConfidenceLoss",
    "build_loss",
    # Aliases
    "MSELoss",
    "PerceptualLoss",
]
