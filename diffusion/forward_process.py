"""Forward (noising) diffusion process following DDPM.

Implements the forward process q(x_t | x_0) and the posterior
q(x_{t-1} | x_t, x_0) as derived in Ho et al. (2020).

Reference:
    - DDPM (Ho et al., NeurIPS 2020), Sections 2 and 3
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from diffusion.schedule import DiffusionSchedule


def _extract(a: Tensor, t: Tensor, x_shape: list[int]) -> Tensor:
    """Gathers values from ``a`` at indices ``t`` and reshapes for broadcasting.

    Args:
        a: 1-D tensor of schedule values, shape ``(T,)``.
        t: Batch of timestep indices, shape ``(B,)``.
        x_shape: Shape of the tensor to broadcast against, ``[B, C, H, W]``.

    Returns:
        Tensor of shape ``(B, 1, 1, 1)`` suitable for element-wise ops with
        tensors of shape ``x_shape``.
    """
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    # Build shape dynamically: (batch_size, 1, 1, 1, ...) for broadcasting
    new_shape = [batch_size] + [1] * (len(x_shape) - 1)
    return out.reshape(new_shape)


class ForwardDiffusion:
    """Forward diffusion process q(x_t | x_0).

    Provides closed-form sampling of noisy images at arbitrary timesteps
    and computation of the tractable posterior q(x_{t-1} | x_t, x_0).

    Args:
        schedule: Precomputed :class:`DiffusionSchedule` instance.
    """

    def __init__(self, schedule: DiffusionSchedule) -> None:
        self.schedule = schedule

    def q_sample(
        self,
        x_0: Tensor,
        t: Tensor,
        noise: Optional[Tensor] = None,
    ) -> Tensor:
        """Samples x_t from q(x_t | x_0) via the reparameterization trick.

        Applies the closed-form forward process:
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

        Args:
            x_0: Clean images, shape ``(B, C, H, W)``.
            t: Timestep indices, shape ``(B,)``, values in ``[0, T)``.
            noise: Pre-sampled Gaussian noise matching ``x_0`` shape.
                Sampled from N(0, I) if ``None``.

        Returns:
            Noisy images x_t with the same shape as ``x_0``.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        shape_list = list(x_0.shape)
        sqrt_alpha_bar = _extract(
            self.schedule.sqrt_alphas_cumprod, t, shape_list
        )
        sqrt_one_minus_alpha_bar = _extract(
            self.schedule.sqrt_one_minus_alphas_cumprod, t, shape_list
        )

        return sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

    def q_posterior_mean_variance(
        self,
        x_0: Tensor,
        x_t: Tensor,
        t: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Computes the posterior q(x_{t-1} | x_t, x_0).

        The posterior is Gaussian with:
            mean = coef1 * x_0 + coef2 * x_t
            variance = beta_tilde_t (precomputed)

        Args:
            x_0: Predicted or true clean images, shape ``(B, C, H, W)``.
            x_t: Noisy images at timestep t, shape ``(B, C, H, W)``.
            t: Timestep indices, shape ``(B,)``.

        Returns:
            Tuple of (posterior_mean, posterior_variance, posterior_log_variance),
            each broadcastable to ``(B, C, H, W)``.
        """
        shape_list = list(x_t.shape)
        coef1 = _extract(self.schedule.posterior_mean_coef1, t, shape_list)
        coef2 = _extract(self.schedule.posterior_mean_coef2, t, shape_list)

        posterior_mean = coef1 * x_0 + coef2 * x_t

        posterior_variance = _extract(
            self.schedule.posterior_variance, t, shape_list
        )
        posterior_log_variance = _extract(
            self.schedule.posterior_log_variance_clipped, t, shape_list
        )

        return posterior_mean, posterior_variance, posterior_log_variance
