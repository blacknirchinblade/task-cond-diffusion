"""
taskcond_diffusion.training
============================
Training loop, EMA, learning rate scheduling, and checkpoint management.

References:
    - EMA: Karras et al., "Analyzing and Improving the Training Dynamics
      of Diffusion Models", CVPR 2024. arXiv:2312.02696
    - Palette training protocol: Saharia et al., SIGGRAPH 2022.

Public API::

    from taskcond_diffusion.training import Trainer
    from taskcond_diffusion.training import EMA
    from taskcond_diffusion.training import build_scheduler
"""

from taskcond_diffusion.training.ema import EMA
from taskcond_diffusion.training.scheduler import build_scheduler
from taskcond_diffusion.training.trainer import Trainer

__all__ = ["Trainer", "EMA", "build_scheduler"]
