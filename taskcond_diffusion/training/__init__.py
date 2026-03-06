"""
taskcond_diffusion.training
============================
Training loop, EMA, learning rate scheduling, and checkpointing.

References
----------
- DDPM (Ho et al., NeurIPS 2020). arXiv:2006.11239
- Improved DDPM (Nichol & Dhariwal, ICML 2021). arXiv:2102.09672
- Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826

Public API::

    from taskcond_diffusion.training import (
        Trainer,
        EMAModel,
        WarmupCosineScheduler,
        build_scheduler,
        restoration_collate,
    )
"""

from taskcond_diffusion.training.ema import EMAModel
from taskcond_diffusion.training.scheduler import WarmupCosineScheduler, build_scheduler
from taskcond_diffusion.training.collate import restoration_collate
from taskcond_diffusion.training.trainer import Trainer

__all__ = [
    "Trainer",
    "EMAModel",
    "WarmupCosineScheduler",
    "build_scheduler",
    "restoration_collate",
]
