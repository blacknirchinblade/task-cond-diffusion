"""
taskcond_diffusion.models
==========================
Neural network architectures for task-conditioned diffusion restoration.

Public API::

    from taskcond_diffusion.models import build_model
    from taskcond_diffusion.models.unet import TaskCondUNet
    from taskcond_diffusion.models.conditioning import TaskEmbedding, TextPromptEncoder
"""

from taskcond_diffusion.models.unet import TaskCondUNet
from taskcond_diffusion.models.factory import build_model

__all__ = [
    "TaskCondUNet",
    "build_model",
]
