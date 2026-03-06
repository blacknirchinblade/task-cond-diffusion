"""
taskcond_diffusion.models.unet
===============================
Time- and task-conditioned UNet backbone.

Architecture based on:
    - Dhariwal & Nichol, "Diffusion Models Beat GANs on Image Synthesis",
      NeurIPS 2021. arXiv:2105.05233
    - Saharia et al., "Palette: Image-to-Image Diffusion Models",
      SIGGRAPH 2022. arXiv:2111.05826

Public API::

    from taskcond_diffusion.models.unet import TaskCondUNet
    from taskcond_diffusion.models.unet.blocks import ResBlock, AttentionBlock
    from taskcond_diffusion.models.unet.embeddings import SinusoidalTimeEmbedding
"""

from taskcond_diffusion.models.unet.unet import TaskCondUNet

__all__ = ["TaskCondUNet"]
