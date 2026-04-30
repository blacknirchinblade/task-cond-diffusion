"""Exponential Moving Average of model parameters.

Maintains a shadow copy of model weights updated with exponential decay,
producing smoother and more stable model outputs during inference.

Reference:
    - Palette (Saharia et al., SIGGRAPH 2022): EMA decay = 0.9999
    - DDPM (Ho et al., NeurIPS 2020): EMA for improved sample quality
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


class EMA:
    """Exponential Moving Average wrapper for PyTorch models.

    Maintains shadow parameters that track the exponential moving average
    of the model's parameters. The shadow model is used for evaluation
    and inference while the original model is used for training.

    Args:
        model: The model whose parameters to track.
        decay: EMA decay factor. Higher values produce smoother averages.
        device: Device to store shadow parameters. If None, uses model device.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        device: Optional[torch.device] = None,
    ) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        self._device = device

        # Detect device from model if not specified
        if self._device is None:
            try:
                first_param = next(model.parameters())
                self._device = first_param.device
            except StopIteration:
                self._device = torch.device("cpu")

        # Initialize shadow parameters on the specified device
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().to(self._device)

    @property
    def device(self) -> torch.device:
        """Returns the device where shadow parameters are stored."""
        return self._device

    def to(self, device: torch.device) -> "EMA":
        """Move shadow parameters to specified device.

        Args:
            device: Target device for shadow parameters.

        Returns:
            Self for chaining.
        """
        self._device = device
        for name in self.shadow:
            self.shadow[name] = self.shadow[name].to(device)
        return self

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow parameters with current model parameters.

        Args:
            model: The model whose parameters to incorporate.
        """
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                # Ensure parameter is on same device as shadow
                param_data = param.data.to(self._device)
                self.shadow[name].mul_(self.decay).add_(
                    param_data, alpha=1.0 - self.decay
                )

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> None:
        """Replace model parameters with shadow (EMA) parameters.

        Saves a backup of the current parameters for later restoration.

        Args:
            model: The model to update in-place.
        """
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                # Move shadow to param device before copying
                param.data.copy_(self.shadow[name].to(param.device))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Restore model parameters from the backup created by :meth:`apply_shadow`.

        Args:
            model: The model to restore in-place.
        """
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}

    def state_dict(self) -> dict:
        """Returns the EMA state as a dict including decay and device info."""
        return {
            "shadow": copy.deepcopy(self.shadow),
            "decay": self.decay,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Loads EMA state from a state dict.

        Args:
            state_dict: Dictionary with "shadow" and optionally "decay" keys.
        """
        # Handle both old format (just shadow dict) and new format
        if "shadow" in state_dict:
            self.shadow = copy.deepcopy(state_dict["shadow"])
            if "decay" in state_dict:
                self.decay = state_dict["decay"]
        else:
            # Legacy format: state_dict is just the shadow parameters
            self.shadow = copy.deepcopy(state_dict)

        # Move loaded parameters to current device
        for name in self.shadow:
            self.shadow[name] = self.shadow[name].to(self._device)
