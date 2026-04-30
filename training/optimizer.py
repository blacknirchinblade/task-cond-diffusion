"""Optimizer and learning rate scheduler factory.

Creates optimizer and scheduler instances from config with support for
AdamW, cosine annealing with warm restarts, and linear warmup.

Reference:
    - Palette (Saharia et al., SIGGRAPH 2022): Adam optimizer, lr=1e-4
    - Restormer (Zamir et al., CVPR 2022): cosine annealing with warmup
"""

from __future__ import annotations

import inspect
import logging
import math

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler


logger = logging.getLogger(__name__)


def _parse_bool_or_auto(value: object, auto_value: bool) -> bool:
    """Parse bool-like config values with support for "auto"."""
    if isinstance(value, bool):
        return value
    if value is None:
        return auto_value

    v = str(value).strip().lower()
    if v == "auto":
        return auto_value
    if v in {"1", "true", "yes", "on"}:
        return True
    if v in {"0", "false", "no", "off"}:
        return False
    return auto_value


def _adamw_supports_fused() -> bool:
    """Check whether current torch AdamW supports fused implementation."""
    try:
        return "fused" in inspect.signature(AdamW).parameters
    except (TypeError, ValueError):
        return False


def create_optimizer(model: nn.Module, config: DictConfig) -> Optimizer:
    """Creates an optimizer from the training config.

    Args:
        model: Model with parameters to optimize.
        config: Full project config with ``training.optimizer`` section.

    Returns:
        Configured optimizer instance.

    Raises:
        ValueError: If the optimizer name is not supported.
    """
    opt_cfg = config.training.optimizer
    name = opt_cfg.name.lower()

    if name == "adamw":
        supports_fused = _adamw_supports_fused()
        fused_requested = _parse_bool_or_auto(
            opt_cfg.get("fused", "auto"),
            auto_value=torch.cuda.is_available(),
        )
        use_fused = bool(fused_requested and supports_fused and torch.cuda.is_available())

        kwargs = {
            "lr": float(opt_cfg.lr),
            "weight_decay": float(opt_cfg.weight_decay),
            "betas": tuple(opt_cfg.betas),
            "eps": float(opt_cfg.get("eps", 1.0e-8)),
        }
        if use_fused:
            kwargs["fused"] = True
            logger.info("Optimizer: AdamW fused=True")
        elif fused_requested and not supports_fused:
            logger.info("Optimizer: fused AdamW requested but not supported in this torch build; using standard AdamW.")

        return AdamW(model.parameters(), **kwargs)

    raise ValueError(f"Unknown optimizer '{name}'. Supported: 'adamw'.")


def create_scheduler(
    optimizer: Optimizer, config: DictConfig, steps_per_epoch: int
) -> _LRScheduler:
    """Creates a learning rate scheduler from the training config.

    Args:
        optimizer: The optimizer to schedule.
        config: Full project config with ``training.scheduler`` section.
        steps_per_epoch: Number of optimizer steps per epoch (for warmup calc).

    Returns:
        Configured LR scheduler instance.

    Raises:
        ValueError: If the scheduler name is not supported.
    """
    sched_cfg = config.training.scheduler
    name = sched_cfg.name.lower()

    total_steps = config.training.epochs * steps_per_epoch
    warmup_steps = sched_cfg.warmup_epochs * steps_per_epoch
    min_lr_ratio = sched_cfg.min_lr / config.training.optimizer.lr

    if name == "cosine_warmup":

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return current_step / max(warmup_steps, 1)
            progress = (current_step - warmup_steps) / max(
                total_steps - warmup_steps, 1
            )
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

        return LambdaLR(optimizer, lr_lambda)

    raise ValueError(f"Unknown scheduler '{name}'. Supported: 'cosine_warmup'.")
