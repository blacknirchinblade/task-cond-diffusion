"""Diffusion module for task-conditioned image restoration.

Provides the complete diffusion pipeline: noise schedules, forward noising,
reverse denoising (DDPM/DDIM), and adaptive sampling with early stopping.
"""

from __future__ import annotations

from diffusion.adaptive_sampler import AdaptiveSampler
from diffusion.forward_process import ForwardDiffusion
from diffusion.reverse_process import ReverseDiffusion
from diffusion.schedule import DiffusionSchedule

__all__ = [
    "DiffusionSchedule",
    "ForwardDiffusion",
    "ReverseDiffusion",
    "AdaptiveSampler",
]
