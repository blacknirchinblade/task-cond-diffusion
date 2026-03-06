"""
taskcond_diffusion.losses
==========================
Loss functions for diffusion training.

References
----------
- Spatial MSE: DDPM (Ho et al., NeurIPS 2020). arXiv:2006.11239
- Focal Frequency Loss: Jiang et al., ICCV 2021. arXiv:2012.12821
- Perceptual Loss: Johnson et al., ECCV 2016. arXiv:1603.08155
- Palette (Saharia et al., SIGGRAPH 2022): combined loss. arXiv:2111.05826

Public API::

    from taskcond_diffusion.losses import (
        MSELoss,
        CharbonnierLoss,
        FocalFrequencyLoss,
        PerceptualLoss,
        CombinedLoss,
        build_loss,
    )
"""

from taskcond_diffusion.losses.spatial import MSELoss, CharbonnierLoss
from taskcond_diffusion.losses.frequency import FocalFrequencyLoss
from taskcond_diffusion.losses.perceptual import PerceptualLoss
from taskcond_diffusion.losses.combined import CombinedLoss
from taskcond_diffusion.losses.factory import build_loss

__all__ = [
    "MSELoss",
    "CharbonnierLoss",
    "FocalFrequencyLoss",
    "PerceptualLoss",
    "CombinedLoss",
    "build_loss",
]
