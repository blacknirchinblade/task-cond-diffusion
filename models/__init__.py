"""
taskcond_diffusion.models
==========================
Neural network architectures for the task-conditioned diffusion model.

Public API::

    from taskcond_diffusion.models import build_model
    from taskcond_diffusion.models.unet import TaskCondUNet
    from taskcond_diffusion.models.conditioning import TaskEmbedding, TextPromptEncoder
"""

from taskcond_diffusion.models.registry import build_model

__all__ = ["build_model"]
