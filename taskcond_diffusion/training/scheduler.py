"""
taskcond_diffusion.training.scheduler
========================================
Learning rate schedulers for diffusion model training.

Provides a cosine decay schedule with linear warmup, following the
convention used in ADM / Palette / Improved DDPM.

References
----------
- Improved DDPM (Nichol & Dhariwal, ICML 2021): cosine schedule.
  arXiv:2102.09672
- Palette (Saharia et al., SIGGRAPH 2022): training schedule.
  arXiv:2111.05826

Public API::

    from taskcond_diffusion.training.scheduler import build_scheduler

Example
-------
>>> optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
>>> scheduler = build_scheduler(optimizer, cfg)
>>> for step in range(total_steps):
...     optimizer.step()
...     scheduler.step()
"""

from __future__ import annotations

import math

import torch
from omegaconf import DictConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def _warmup_cosine_lambda(
    current_step: int,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float,
) -> float:
    """LambdaLR multiplier: linear warmup → cosine decay → min_lr_ratio."""
    if current_step < num_warmup_steps:
        return float(current_step) / max(1, num_warmup_steps)
    if current_step >= num_training_steps:
        return min_lr_ratio
    progress = float(current_step - num_warmup_steps) / max(
        1, num_training_steps - num_warmup_steps
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


class WarmupCosineScheduler(LambdaLR):
    """Cosine decay with linear warmup.

    Parameters
    ----------
    optimizer : Optimizer
        Wrapped optimiser.
    num_warmup_steps : int
        Steps over which LR linearly ramps from 0 to ``base_lr``.
    num_training_steps : int
        Total training steps.  LR decays to ``min_lr_ratio * base_lr``
        at step ``num_training_steps``.
    min_lr_ratio : float
        Fraction of ``base_lr`` to which cosine decay floors
        (default ``0.0``).
    last_epoch : int
        Resume offset (default ``-1``).

    Example
    -------
    >>> sched = WarmupCosineScheduler(opt, warmup_steps=1000, total_steps=100_000)
    >>> sched.get_last_lr()   # after scheduler init, last LR = 0
    """

    def __init__(
        self,
        optimizer: Optimizer,
        num_warmup_steps: int,
        num_training_steps: int,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.num_warmup_steps = num_warmup_steps
        self.num_training_steps = num_training_steps
        self.min_lr_ratio = min_lr_ratio

        super().__init__(
            optimizer,
            lr_lambda=lambda step: _warmup_cosine_lambda(
                step, num_warmup_steps, num_training_steps, min_lr_ratio
            ),
            last_epoch=last_epoch,
        )


def build_scheduler(optimizer: Optimizer, cfg: DictConfig) -> LambdaLR:
    """Build a learning rate scheduler from config.

    Parameters
    ----------
    optimizer : Optimizer
        The optimiser to wrap.
    cfg : DictConfig
        Scheduler config node.  Expected keys:

        - ``type``              : ``"warmup_cosine"`` (only option for now)
        - ``num_warmup_steps``  : int (default 1000)
        - ``num_training_steps``: int (required for warmup_cosine)
        - ``min_lr_ratio``      : float (default 0.0)

    Returns
    -------
    LambdaLR
        Configured scheduler.

    Raises
    ------
    ValueError
        If ``cfg.type`` is unknown.

    Example
    -------
    >>> cfg = OmegaConf.create({"type": "warmup_cosine", "num_training_steps": 50000})
    >>> scheduler = build_scheduler(optimizer, cfg)
    """
    stype: str = str(cfg.get("type", "warmup_cosine")).lower()

    if stype == "warmup_cosine":
        num_warmup   = int(cfg.get("num_warmup_steps", 1000))
        num_training = int(cfg.get("num_training_steps", 100_000))
        min_lr_ratio = float(cfg.get("min_lr_ratio", 0.0))
        return WarmupCosineScheduler(
            optimizer,
            num_warmup_steps=num_warmup,
            num_training_steps=num_training,
            min_lr_ratio=min_lr_ratio,
        )

    raise ValueError(
        f"build_scheduler: unknown scheduler type '{stype}'. "
        "Supported: ['warmup_cosine']"
    )
