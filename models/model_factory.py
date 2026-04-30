"""Model factory for TaskCondDiff.

Provides a single entry point for building model instances from config,
eliminating duplication across training and evaluation scripts.
"""

from __future__ import annotations

from omegaconf import DictConfig
from torch import nn

from models.unet.unet import ConditionalUNet
from models.unet.task_conditioned_unet import TaskConditionedUNet


def build_model(config: DictConfig) -> nn.Module:
    """Builds the appropriate model based on config.

    Args:
        config: Full project config (or a model sub-config).

    Returns:
        Model instance (ConditionalUNet or TaskConditionedUNet).

    Raises:
        ValueError: If the model name is not recognized.
    """
    # Support both full config (with model sub-key) and model-only config
    if hasattr(config, "model"):
        model_cfg = config.model
    else:
        model_cfg = config

    name = str(model_cfg.get("name", "conditional_unet")).lower()
    task_cfg = model_cfg.get("task_conditioning", {})
    task_conditioning_enabled = bool(task_cfg.get("enabled", False))

    if task_conditioning_enabled:
        return TaskConditionedUNet(config)

    if name in ("conditional_unet", "unet"):
        return ConditionalUNet(config)

    if name in ("taskconditionedunet", "task_cond_unet", "taskcondunet"):
        return TaskConditionedUNet(config)

    raise ValueError(
        f"Unknown model '{name}'. "
        "Supported: 'conditional_unet', 'taskconditionedunet'."
    )
