"""
taskcond_diffusion.training.ema
==================================
Exponential Moving Average (EMA) model weight tracker.

Maintains a shadow copy of model parameters and updates it after each
training step according to ``shadow = decay * shadow + (1 - decay) * param``.
EMA weights are used for inference and validation — they produce smoother,
higher-quality predictions than the last-step weights.

References
----------
- Improved DDPM (Nichol & Dhariwal, ICML 2021). arXiv:2102.09672
- Karras et al., "Elucidating the Design Space of Diffusion Models",
  NeurIPS 2022. arXiv:2206.00364

Public API::

    from taskcond_diffusion.training.ema import EMAModel

Example
-------
>>> ema = EMAModel(model, decay=0.9999)
>>> for batch in loader:
...     optimizer.step()
...     ema.update(model)   # call after every optimiser step
>>> with ema.average_parameters(model):
...     preds = model(x)    # uses EMA weights
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


class EMAModel:
    """Exponential moving average of model parameters.

    Parameters
    ----------
    model : nn.Module
        The model whose parameters will be tracked.
    decay : float
        EMA decay rate (default ``0.9999``).  Values close to 1 give
        slow-moving, stable averages; lower values react faster to
        recent training updates.
    update_after_step : int
        Number of optimiser steps before EMA updates begin (default 0).
        Useful to let the model settle before tracking starts.

    Example
    -------
    >>> model = nn.Linear(4, 2)
    >>> ema   = EMAModel(model, decay=0.999)
    >>> ema.update(model)          # call after each optimiser.step()
    >>> with ema.average_parameters(model):
    ...     out = model(torch.randn(1, 4))
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        update_after_step: int = 0,
    ) -> None:
        self.decay = float(decay)
        self.update_after_step = int(update_after_step)
        self._step: int = 0

        # Deep-copy model parameters into shadow storage (CPU to save VRAM)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone().cpu()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def update(self, model: nn.Module) -> None:
        """Update EMA shadow parameters from *model*'s current weights.

        Parameters
        ----------
        model : nn.Module
            Live model after an optimiser step.
        """
        self._step += 1
        if self._step <= self.update_after_step:
            # Copy params directly until burn-in completes
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    self.shadow[name].copy_(param.detach().cpu())
            return

        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                shadow = self.shadow[name]
                shadow.mul_(self.decay).add_(
                    param.detach().cpu(), alpha=1.0 - self.decay
                )

    def apply_shadow(self, model: nn.Module) -> None:
        """Copy EMA shadow parameters **into** *model* in-place.

        Use in conjunction with :meth:`restore` to temporarily switch the
        model to EMA weights for validation.

        Parameters
        ----------
        model : nn.Module
            Target model whose parameters will be overwritten.
        """
        device = next(model.parameters()).device
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name].to(device))

    def restore(self, model: nn.Module, backup: dict[str, torch.Tensor]) -> None:
        """Restore *model* parameters from *backup* (created by :meth:`average_parameters`).

        Parameters
        ----------
        model : nn.Module
            Model to restore.
        backup : dict[str, torch.Tensor]
            Parameter snapshot as returned inside :meth:`average_parameters`.
        """
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Context manager that temporarily applies EMA weights to *model*.

        On enter: saves current weights, loads EMA shadow weights.
        On exit:  restores saved weights.

        Parameters
        ----------
        model : nn.Module
            Model to temporarily switch to EMA weights.

        Example
        -------
        >>> with ema.average_parameters(model):
        ...     val_loss = evaluate(model, val_loader)
        """
        backup = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.apply_shadow(model)
        try:
            yield
        finally:
            self.restore(model, backup)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Return serialisable state for checkpointing."""
        return {
            "decay": self.decay,
            "step": self._step,
            "shadow": {k: v.clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        """Load state from a previously checkpointed :meth:`state_dict`."""
        self.decay = state["decay"]
        self._step = state["step"]
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}

    def __repr__(self) -> str:
        return (
            f"EMAModel(decay={self.decay}, step={self._step}, "
            f"params={len(self.shadow)})"
        )
