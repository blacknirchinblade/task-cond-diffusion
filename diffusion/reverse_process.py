"""Reverse (denoising) diffusion process for DDPM and DDIM sampling.

Implements the learned reverse process p_theta(x_{t-1} | x_t) for both
DDPM (Ho et al., 2020) and DDIM (Song et al., ICLR 2021) formulations.

Reference:
    - DDPM (Ho et al., NeurIPS 2020), Section 3.2 — reverse process
    - DDIM (Song et al., ICLR 2021) — deterministic and stochastic sampling
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm
from omegaconf import DictConfig

from diffusion.schedule import DiffusionSchedule
from diffusion.forward_process import ForwardDiffusion, _extract


class ReverseDiffusion:
    """Reverse diffusion process with DDPM and DDIM sampling.

    Wraps a noise-predicting model and a precomputed schedule to perform
    iterative denoising. Supports full DDPM sampling and accelerated DDIM
    sampling with configurable stochasticity.

    Args:
        schedule: Precomputed :class:`DiffusionSchedule` instance.
        config: OmegaConf config containing the ``diffusion`` section.
    """

    def __init__(self, schedule: DiffusionSchedule, config: DictConfig) -> None:
        self.schedule = schedule
        self.config = config.diffusion
        self.num_timesteps = schedule.num_timesteps
        self.forward_process = ForwardDiffusion(schedule)

    def predict_x0_from_noise(
        self,
        x_t: Tensor,
        t: Tensor,
        noise: Tensor,
    ) -> Tensor:
        """Recovers the predicted x_0 from x_t and predicted noise.

        Uses the reparameterization:
            x_0 = (x_t - sqrt(1 - alpha_bar_t) * noise) / sqrt(alpha_bar_t)

        Args:
            x_t: Noisy images at timestep t, shape ``(B, C, H, W)``.
            t: Timestep indices, shape ``(B,)``.
            noise: Predicted noise from the model, shape ``(B, C, H, W)``.

        Returns:
            Predicted clean images x_0, shape ``(B, C, H, W)``.
        """
        shape_list = list(x_t.shape)
        sqrt_alpha_bar = _extract(
            self.schedule.sqrt_alphas_cumprod, t, shape_list
        )
        sqrt_one_minus_alpha_bar = _extract(
            self.schedule.sqrt_one_minus_alphas_cumprod, t, shape_list
        )
        return (x_t - sqrt_one_minus_alpha_bar * noise) / sqrt_alpha_bar

    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: Tensor,
        t: Tensor,
        condition: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Computes the mean and variance of p_theta(x_{t-1} | x_t).

        Runs the model to predict noise, recovers x_0, then uses the
        analytic posterior q(x_{t-1} | x_t, x_0) as the reverse distribution.

        Args:
            model: Noise-predicting network with signature
                ``model(x_t, t, condition, task_id=None) -> noise`` or
                ``model(...) -> {"noise_pred": Tensor, ...}``.
            x_t: Noisy images, shape ``(B, C, H, W)``.
            t: Timestep indices, shape ``(B,)``.
            condition: Conditioning input (e.g. degraded image),
                shape ``(B, C, H, W)``.
            task_id: Optional task identifier for multi-task models.

        Returns:
            Tuple of (model_mean, posterior_variance, posterior_log_variance),
            each broadcastable to ``(B, C, H, W)``.
        """
        model_output = model(x_t, t, condition, task_id=task_id)

        # Handle both dict output (new UNet with confidence head) and tensor output
        if isinstance(model_output, dict):
            predicted_noise = model_output["noise_pred"]
        else:
            predicted_noise = model_output

        x_0_pred = self.predict_x0_from_noise(x_t, t, predicted_noise)
        x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

        model_mean, posterior_variance, posterior_log_variance = (
            self.forward_process.q_posterior_mean_variance(x_0_pred, x_t, t)
        )

        return model_mean, posterior_variance, posterior_log_variance

    @torch.inference_mode()
    def p_sample(
        self,
        model: nn.Module,
        x_t: Tensor,
        t: Tensor,
        condition: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> Tensor:
        """Performs a single DDPM reverse step.

        Samples x_{t-1} ~ p_theta(x_{t-1} | x_t) using the predicted mean
        and variance. At t=0, returns the mean directly (no noise added).

        Args:
            model: Noise-predicting network.
            x_t: Noisy images at timestep t, shape ``(B, C, H, W)``.
            t: Timestep indices, shape ``(B,)``.
            condition: Conditioning input, shape ``(B, C, H, W)``.
            task_id: Optional task identifier.

        Returns:
            Denoised images x_{t-1}, shape ``(B, C, H, W)``.
        """
        model_mean, _, model_log_variance = self.p_mean_variance(
            model, x_t, t, condition, task_id=task_id
        )

        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x_t.ndim - 1)))

        return model_mean + nonzero_mask * torch.exp(0.5 * model_log_variance) * noise

    @torch.inference_mode()
    def p_sample_loop(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        condition: Tensor,
        task_id: Optional[Tensor] = None,
        progress: bool = True,
    ) -> Tensor:
        """Full DDPM reverse sampling loop from t=T-1 to t=0.

        Starting from pure Gaussian noise, iteratively denoises using the
        learned reverse process.

        Args:
            model: Noise-predicting network.
            shape: Shape of the output tensor, ``(B, C, H, W)``.
            condition: Conditioning input, shape ``(B, C, H, W)``.
            task_id: Optional task identifier.
            progress: Whether to display a tqdm progress bar.

        Returns:
            Sampled images, shape ``(B, C, H, W)``.
        """
        device = condition.device
        batch_size = shape[0]
        x = torch.randn(shape, device=device)

        timesteps = reversed(range(self.num_timesteps))
        if progress:
            timesteps = tqdm(timesteps, desc="DDPM Sampling", total=self.num_timesteps)

        for i in timesteps:
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, condition, task_id=task_id)

        return x

    @torch.inference_mode()
    def ddim_sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        condition: Tensor,
        task_id: Optional[Tensor] = None,
        steps: Optional[int] = None,
        eta: float = 0.0,
        progress: bool = True,
    ) -> Tensor:
        """DDIM accelerated sampling (Song et al., ICLR 2021).

        Uses a uniformly-spaced subsequence of the full diffusion timesteps
        for faster generation. When ``eta=0``, sampling is fully deterministic.

        Args:
            model: Noise-predicting network.
            shape: Shape of the output tensor, ``(B, C, H, W)``.
            condition: Conditioning input, shape ``(B, C, H, W)``.
            task_id: Optional task identifier.
            steps: Number of DDIM steps. Defaults to config value.
            eta: Stochasticity parameter. 0 = deterministic, 1 = DDPM-like.
            progress: Whether to display a tqdm progress bar.

        Returns:
            Sampled images, shape ``(B, C, H, W)``.
        """
        device = condition.device
        batch_size = shape[0]

        if steps is None:
            steps = self.config.sampling.ddim_steps

        ddim_timesteps = torch.linspace(
            0, self.num_timesteps - 1, steps, dtype=torch.long, device=device
        )

        x = torch.randn(shape, device=device)

        # Create timestep pairs: (t_curr, t_prev) going from high noise to low
        # Reversed timesteps: [999, 666, 333, 0] -> pairs: [(999,666), (666,333), (333,0)]
        reversed_timesteps = list(reversed(ddim_timesteps.tolist()))
        time_pairs = list(zip(reversed_timesteps[:-1], reversed_timesteps[1:]))

        iterator = time_pairs
        if progress:
            iterator = tqdm(iterator, desc="DDIM Sampling", total=len(time_pairs))

        for t_curr, t_prev in iterator:
            t_batch = torch.full(
                (batch_size,), int(t_curr), device=device, dtype=torch.long
            )

            model_output = model(x, t_batch, condition, task_id=task_id)
            if isinstance(model_output, dict):
                predicted_noise = model_output["noise_pred"]
            else:
                predicted_noise = model_output
            x_0_pred = self.predict_x0_from_noise(x, t_batch, predicted_noise)
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

            if t_prev == 0:
                x = x_0_pred
                continue

            shape_list = list(x.shape)
            alpha_bar_t = _extract(
                self.schedule.alphas_cumprod, t_batch, shape_list
            )
            t_prev_batch = torch.full(
                (batch_size,), int(t_prev), device=device, dtype=torch.long
            )
            alpha_bar_t_prev = _extract(
                self.schedule.alphas_cumprod, t_prev_batch, shape_list
            )

            sigma = (
                eta
                * torch.sqrt(
                    (1.0 - alpha_bar_t_prev)
                    / (1.0 - alpha_bar_t)
                    * (1.0 - alpha_bar_t / alpha_bar_t_prev)
                )
            )

            dir_xt = torch.sqrt(1.0 - alpha_bar_t_prev - sigma**2) * predicted_noise

            noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)

            x = (
                torch.sqrt(alpha_bar_t_prev) * x_0_pred
                + dir_xt
                + sigma * noise
            )

        return x

    @torch.inference_mode()
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        condition: Tensor,
        task_id: Optional[Tensor] = None,
        method: Optional[str] = None,
    ) -> Tensor:
        """Unified sampling interface dispatching to DDPM or DDIM.

        Args:
            model: Noise-predicting network.
            shape: Shape of the output tensor, ``(B, C, H, W)``.
            condition: Conditioning input, shape ``(B, C, H, W)``.
            task_id: Optional task identifier.
            method: Sampling method, ``"ddpm"`` or ``"ddim"``. Defaults to
                the value in config.

        Returns:
            Sampled images, shape ``(B, C, H, W)``.

        Raises:
            ValueError: If method is not ``"ddpm"`` or ``"ddim"``.
        """
        if method is None:
            method = self.config.sampling.method

        if method == "ddpm":
            return self.p_sample_loop(model, shape, condition, task_id=task_id)

        if method == "ddim":
            return self.ddim_sample(
                model,
                shape,
                condition,
                task_id=task_id,
                steps=self.config.sampling.ddim_steps,
                eta=self.config.sampling.ddim_eta,
            )

        raise ValueError(
            f"Unknown sampling method '{method}'. Supported: 'ddpm', 'ddim'."
        )
