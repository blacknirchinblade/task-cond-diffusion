"""
taskcond_diffusion.losses
==========================
Loss functions for diffusion training.

References:
    - Spatial MSE: DDPM (Ho et al., NeurIPS 2020)
    - Focal Frequency Loss: Jiang et al., ICCV 2021. arXiv:2012.12821

Public API (available after Phase 6 implementation)::

    from taskcond_diffusion.losses import build_loss, CombinedLoss
"""
