"""Adaptive diffusion sampler with early stopping via confidence estimation.

Extension 1: Uses a lightweight confidence model to evaluate the quality of
intermediate samples during reverse diffusion and stops early when confidence
exceeds a configurable threshold, reducing computation for easy samples.

Reference:
    - Inspired by progressive distillation (Salimans & Ho, ICLR 2022)
      and early-exit strategies in iterative refinement models.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor
from tqdm import tqdm
from omegaconf import DictConfig

from diffusion.schedule import DiffusionSchedule
from diffusion.reverse_process import ReverseDiffusion
from diffusion.forward_process import _extract

logger = logging.getLogger(__name__)


class AdaptiveSampler:
    """Adaptive reverse diffusion with confidence-based early stopping.

    Wraps :class:`ReverseDiffusion` to provide variable-length sampling:
    at each reverse step, a confidence model evaluates the current sample
    and stops iteration early when confidence exceeds a threshold.

    Args:
        reverse_diffusion: Underlying :class:`ReverseDiffusion` instance.
        config: OmegaConf config containing ``diffusion.adaptive_sampling``
            section with keys ``confidence_threshold``, ``min_steps``,
            and ``max_steps``.
        confidence_model: Network that scores sample quality. Signature:
            ``confidence_model(x, condition) -> Tensor`` returning a scalar
            confidence in ``[0, 1]`` per batch element.
    """

    def __init__(
        self,
        reverse_diffusion: ReverseDiffusion,
        config: DictConfig,
        confidence_model: nn.Module,
    ) -> None:
        self.reverse_diffusion = reverse_diffusion
        self.schedule = reverse_diffusion.schedule
        self.num_timesteps = reverse_diffusion.num_timesteps
        self.confidence_model = confidence_model

        adaptive_cfg = config.diffusion.adaptive_sampling
        self.confidence_threshold: float = adaptive_cfg.confidence_threshold
        self.min_steps: int = adaptive_cfg.min_steps
        self.max_steps: int = adaptive_cfg.max_steps

    @torch.no_grad()
    def adaptive_sample(
        self,
        model: nn.Module,
        confidence_model: nn.Module,
        shape: tuple[int, ...],
        condition: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> tuple[Tensor, int]:
        """Runs reverse diffusion with confidence-based early stopping.

        Starts from Gaussian noise and iteratively denoises. After each step
        (once past ``min_steps``), the confidence model evaluates the current
        sample. If all samples in the batch exceed the confidence threshold,
        diffusion stops early.

        Args:
            model: Noise-predicting network with signature
                ``model(x_t, t, condition, task_id=None) -> noise``.
            confidence_model: Quality scoring network with signature
                ``confidence_model(x, condition) -> Tensor`` returning
                per-sample confidence in ``[0, 1]``.
            shape: Shape of the output tensor, ``(B, C, H, W)``.
            condition: Conditioning input, shape ``(B, C, H, W)``.
            task_id: Optional task identifier.

        Returns:
            Tuple of:
                - Sampled images, shape ``(B, C, H, W)``.
                - Number of reverse steps actually executed.
        """
        device = condition.device
        batch_size = shape[0]

        effective_max = min(self.max_steps, self.num_timesteps)

        step_indices = torch.linspace(
            0, self.num_timesteps - 1, effective_max, dtype=torch.long, device=device
        )
        reversed_steps = list(reversed(step_indices.tolist()))

        x = torch.randn(shape, device=device)

        steps_used = 0
        iterator = tqdm(
            enumerate(reversed_steps),
            desc="Adaptive Sampling",
            total=len(reversed_steps),
        )

        for step_idx, t_val in iterator:
            t_batch = torch.full(
                (batch_size,), int(t_val), device=device, dtype=torch.long
            )

            predicted_noise = model(x, t_batch, condition, task_id=task_id)
            if isinstance(predicted_noise, dict):
                predicted_noise = predicted_noise["noise_pred"]
            x_0_pred = self.reverse_diffusion.predict_x0_from_noise(
                x, t_batch, predicted_noise
            )
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

            if t_val == 0:
                x = x_0_pred
                steps_used = step_idx + 1
                break

            alpha_bar_t = _extract(
                self.schedule.alphas_cumprod, t_batch, x.shape
            )

            next_t_val = reversed_steps[step_idx + 1] if step_idx + 1 < len(reversed_steps) else 0
            if next_t_val == 0:
                x = x_0_pred
                steps_used = step_idx + 1
                break

            next_t_batch = torch.full(
                (batch_size,), int(next_t_val), device=device, dtype=torch.long
            )
            alpha_bar_t_prev = _extract(
                self.schedule.alphas_cumprod, next_t_batch, x.shape
            )

            dir_xt = torch.sqrt(1.0 - alpha_bar_t_prev / alpha_bar_t) * predicted_noise
            x = torch.sqrt(alpha_bar_t_prev) * x_0_pred + dir_xt

            steps_used = step_idx + 1

            if steps_used >= self.min_steps:
                confidence = confidence_model(x, condition)
                if confidence.dim() > 1:
                    confidence = confidence.view(batch_size)

                if (confidence >= self.confidence_threshold).all():
                    logger.info(
                        "Adaptive sampling stopped early at step %d/%d "
                        "(confidence: min=%.4f, mean=%.4f).",
                        steps_used,
                        effective_max,
                        confidence.min().item(),
                        confidence.mean().item(),
                    )
                    break

        logger.info(
            "Adaptive sampling completed: %d/%d steps used.", steps_used, effective_max
        )

        return x, steps_used
