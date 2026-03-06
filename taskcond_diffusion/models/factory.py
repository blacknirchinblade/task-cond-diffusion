"""
taskcond_diffusion.models.factory
===================================
Config-driven model factory.

Public API::

    from taskcond_diffusion.models.factory import build_model

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.load("configs/base/model.yaml").model
>>> model = build_model(cfg)
"""

from __future__ import annotations

import torch.nn as nn
from omegaconf import DictConfig

from taskcond_diffusion.models.unet.unet import TaskCondUNet

_MODEL_REGISTRY: dict[str, type] = {
    "TaskCondUNet": TaskCondUNet,
    "taskcond_unet": TaskCondUNet,
}


def build_model(cfg: DictConfig) -> nn.Module:
    """Instantiate a model from config.

    Parameters
    ----------
    cfg : DictConfig
        Model config node (``configs/base/model.yaml``).
        Must contain a ``name`` key identifying the model class.

    Returns
    -------
    nn.Module
        Constructed model.

    Raises
    ------
    ValueError
        If ``cfg.name`` is not in the registry.

    Example
    -------
    >>> model = build_model(OmegaConf.load("configs/base/model.yaml").model)
    """
    name: str = str(cfg.get("name", "TaskCondUNet"))

    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. "
            f"Available: {list(_MODEL_REGISTRY.keys())}."
        )

    return _MODEL_REGISTRY[name](cfg)
