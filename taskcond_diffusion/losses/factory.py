"""
taskcond_diffusion.losses.factory
====================================
Config-driven loss function builder.

Reads a ``loss`` config node (OmegaConf / Hydra) and returns the
appropriate loss module.

Supported loss names
--------------------
- ``"combined"``     → :class:`CombinedLoss`  (default)
- ``"mse"``          → :class:`MSELoss`
- ``"charbonnier"``  → :class:`CharbonnierLoss`
- ``"focal_freq"``   → :class:`FocalFrequencyLoss`
- ``"perceptual"``   → :class:`PerceptualLoss`

Public API::

    from taskcond_diffusion.losses.factory import build_loss

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.create({"name": "mse"})
>>> loss = build_loss(cfg)
>>> isinstance(loss, MSELoss)
True
"""

from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from taskcond_diffusion.losses.spatial import CharbonnierLoss, MSELoss
from taskcond_diffusion.losses.frequency import FocalFrequencyLoss
from taskcond_diffusion.losses.perceptual import PerceptualLoss
from taskcond_diffusion.losses.combined import CombinedLoss


_REGISTRY: dict[str, type] = {
    "mse": MSELoss,
    "charbonnier": CharbonnierLoss,
    "focal_freq": FocalFrequencyLoss,
    "perceptual": PerceptualLoss,
    "combined": CombinedLoss,
}


def build_loss(cfg: DictConfig) -> nn.Module:
    """Instantiate a loss module from config.

    Parameters
    ----------
    cfg : DictConfig
        Loss config node.  Must contain ``name`` (string key into the
        registry).  Additional keys are passed to ``CombinedLoss`` (the
        only constructor that takes a config).  Simple losses
        (``MSELoss``, ``CharbonnierLoss``) are constructed with their
        own defaults; override them via the sub-keys described in each
        class docstring.

    Returns
    -------
    nn.Module
        Instantiated loss module.

    Raises
    ------
    ValueError
        If ``cfg.name`` is not a registered loss key.

    Example
    -------
    >>> cfg = OmegaConf.create({"name": "combined", "spatial": {"type": "charbonnier"}})
    >>> loss = build_loss(cfg)
    >>> isinstance(loss, CombinedLoss)
    True
    """
    name: str = str(cfg.get("name", "combined")).lower()

    if name not in _REGISTRY:
        raise ValueError(
            f"build_loss: unknown loss '{name}'. "
            f"Available: {sorted(_REGISTRY.keys())}"
        )

    cls = _REGISTRY[name]

    # CombinedLoss takes the full cfg; simple losses use their defaults
    if cls is CombinedLoss:
        return cls(cfg)

    if cls is MSELoss:
        reduction = str(cfg.get("reduction", "mean"))
        return cls(reduction=reduction)

    if cls is CharbonnierLoss:
        eps = float(cfg.get("eps", 1e-3))
        reduction = str(cfg.get("reduction", "mean"))
        return cls(eps=eps, reduction=reduction)

    if cls is FocalFrequencyLoss:
        return cls(
            loss_weight=float(cfg.get("weight", 1.0)),
            alpha=float(cfg.get("alpha", 1.0)),
            patch_factor=int(cfg.get("patch_factor", 1)),
            log_matrix=bool(cfg.get("log_matrix", False)),
        )

    if cls is PerceptualLoss:
        layer_ids = list(cfg.get("layer_ids", [3, 8, 15]))
        return cls(
            layer_ids=layer_ids,
            loss_weight=float(cfg.get("weight", 0.1)),
            normalize_input=bool(cfg.get("normalize_input", True)),
        )

    return cls()  # fallback
