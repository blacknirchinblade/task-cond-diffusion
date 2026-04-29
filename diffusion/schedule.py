"""Diffusion noise schedule computation for DDPM and DDIM.

Precomputes all schedule-dependent quantities (betas, alphas, cumulative
products, posterior statistics) needed by the forward and reverse diffusion
processes. Supports linear (Ho et al., 2020) and cosine (Nichol & Dhariwal,
2021) beta schedules.

Reference:
    - DDPM (Ho et al., NeurIPS 2020): linear beta schedule
    - Improved DDPM (Nichol & Dhariwal, ICML 2021): cosine beta schedule
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from omegaconf import DictConfig


class DiffusionSchedule:
    """Precomputed diffusion schedule with all derived quantities.

    Computes betas, alphas, cumulative products, and posterior statistics
    required by the forward and reverse diffusion processes. All intermediate
    computations use float64 for numerical precision; final tensors are
    stored as float32.

    Args:
        config: OmegaConf config containing a ``diffusion`` section with keys
            ``num_timesteps``, ``beta_schedule``, ``beta_start``, and ``beta_end``.
    """

    def __init__(self, config: DictConfig) -> None:
        self.num_timesteps: int = config.diffusion.num_timesteps
        self.beta_schedule: str = config.diffusion.beta_schedule

        betas_64 = self._build_betas(config).double()

        alphas_64 = 1.0 - betas_64
        alphas_cumprod_64 = torch.cumprod(alphas_64, dim=0)
        alphas_cumprod_prev_64 = torch.cat(
            [torch.ones(1, dtype=torch.float64), alphas_cumprod_64[:-1]]
        )

        posterior_variance_64 = (
            betas_64 * (1.0 - alphas_cumprod_prev_64) / (1.0 - alphas_cumprod_64)
        )

        self.betas = betas_64.float()
        self.alphas = alphas_64.float()
        self.alphas_cumprod = alphas_cumprod_64.float()
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod_64).float()
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            1.0 - alphas_cumprod_64
        ).float()
        self.posterior_mean_coef1 = (
            betas_64
            * torch.sqrt(alphas_cumprod_prev_64)
            / (1.0 - alphas_cumprod_64)
        ).float()
        self.posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev_64)
            * torch.sqrt(alphas_64)
            / (1.0 - alphas_cumprod_64)
        ).float()
        self.posterior_variance = posterior_variance_64.float()
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(posterior_variance_64, min=1e-20)
        ).float()

    def _build_betas(self, config: DictConfig) -> torch.Tensor:
        """Builds the beta schedule tensor.

        Args:
            config: Full config with ``diffusion`` section.

        Returns:
            1-D tensor of shape ``(num_timesteps,)`` in float64.

        Raises:
            ValueError: If ``beta_schedule`` is not ``"linear"`` or ``"cosine"``.
        """
        T = self.num_timesteps

        if self.beta_schedule == "linear":
            return torch.linspace(
                config.diffusion.beta_start,
                config.diffusion.beta_end,
                T,
                dtype=torch.float64,
            )

        if self.beta_schedule == "cosine":
            return self._cosine_betas(T)

        raise ValueError(
            f"Unknown beta schedule '{self.beta_schedule}'. "
            "Supported: 'linear', 'cosine'."
        )

    @staticmethod
    def _cosine_betas(T: int, s: float = 0.008) -> torch.Tensor:
        """Cosine schedule from Improved DDPM (Nichol & Dhariwal, 2021).

        Computes alpha_bar(t) = f(t) / f(0) where
        f(t) = cos((t/T + s) / (1 + s) * pi/2)^2, then derives betas.

        Args:
            T: Total number of diffusion timesteps.
            s: Small offset to prevent beta from being too small near t=0.

        Returns:
            1-D tensor of betas with shape ``(T,)`` in float64.
        """
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((steps / T) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
        alphas_cumprod = f / f[0]
        betas = 1.0 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        return torch.clamp(betas, min=0.0, max=0.999)

    def to(self, device: torch.device | str) -> DiffusionSchedule:
        """Moves all precomputed tensors to the specified device.

        Args:
            device: Target device (e.g. ``"cuda:0"``, ``torch.device("cpu")``).

        Returns:
            Self, for method chaining.
        """
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(
            device
        )
        self.posterior_mean_coef1 = self.posterior_mean_coef1.to(device)
        self.posterior_mean_coef2 = self.posterior_mean_coef2.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        self.posterior_log_variance_clipped = self.posterior_log_variance_clipped.to(
            device
        )
        return self
