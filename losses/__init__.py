"""
taskcond_diffusion.losses
==========================
Loss functions for diffusion model training.

References:
    - Spatial MSE: DDPM (Ho et al., NeurIPS 2020)
    - Focal Frequency Loss: Jiang et al., ICCV 2021. arXiv:2012.12821
    - LPIPS: Zhang et al., CVPR 2018. arXiv:1801.03924

Public API::

    from taskcond_diffusion.losses import build_loss
    from taskcond_diffusion.losses import MSELoss
    from taskcond_diffusion.losses import FocalFrequencyLoss
    from taskcond_diffusion.losses import PerceptualLoss
    from taskcond_diffusion.losses import CombinedLoss
"""

from taskcond_diffusion.losses.combined import CombinedLoss
from taskcond_diffusion.losses.factory import build_loss
from taskcond_diffusion.losses.frequency import FocalFrequencyLoss
from taskcond_diffusion.losses.perceptual import PerceptualLoss
from taskcond_diffusion.losses.spatial import CharbonnierLoss, MSELoss

__all__ = [
    "build_loss",
    "MSELoss",
    "CharbonnierLoss",
    "FocalFrequencyLoss",
    "PerceptualLoss",
    "CombinedLoss",
]
