"""
taskcond_diffusion.diffusion.gaussian_diffusion
================================================
Core Gaussian diffusion process: training losses and reverse-process
mean/variance prediction.

References
----------
- Ho et al., "Denoising Diffusion Probabilistic Models",
  NeurIPS 2020. arXiv:2006.11239
- Saharia et al., "Palette: Image-to-Image Diffusion Models",
  SIGGRAPH 2022. arXiv:2111.05826
- Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models",
  NeurIPS 2021. arXiv:2102.09672

Math Reference
--------------
The model is trained to predict the noise ε (epsilon prediction, default)
or the clean image x_0 (x_start prediction), or the "velocity" v.

Epsilon prediction (Palette / SR3 default)::

    Loss = E_{x_0, ε, t}[ ||ε - ε_θ(x_t, t, cond, task_id)||² ]

x_0 prediction::

    x̂_0 = (x_t - sqrt(1-ᾱ_t)*ε_θ) / sqrt(ᾱ_t)

v-prediction (Salimans & Ho, 2022)::

    v_t = sqrt(ᾱ_t)*ε - sqrt(1-ᾱ_t)*x_0

Example
-------
>>> diffusion = GaussianDiffusion(schedule, cfg)
>>> losses = diffusion.training_losses(model, x_start, t, condition, task_id)
>>> losses["loss"].backward()
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig

from taskcond_diffusion.diffusion.schedule import NoiseSchedule, _extract


class GaussianDiffusion:
    """Implements training losses and reverse-process inference for DDPM.

    This class is *stateless with respect to the neural network* — it holds
    only the mathematical quantities of the diffusion process. The UNet model
    is passed at call time, keeping the design modular.

    Parameters
    ----------
    schedule : NoiseSchedule
        Precomputed noise schedule (see ``taskcond_diffusion.diffusion.schedule``).
    cfg : DictConfig
        Must contain:

        - ``prediction_type`` : ``"epsilon"`` | ``"x_start"`` | ``"v"``
          (default ``"epsilon"``)
        - ``loss_type``       : ``"mse"`` | ``"huber"``  (default ``"mse"``)
        - ``clip_denoised``   : bool, clip predicted x_0 to [-1, 1]
          (default ``True``)
        - ``model_var_type``  : ``"fixed_small"`` | ``"fixed_large"`` | ``"learned_range"``
          (default ``"fixed_small"``)
    """

    PREDICTION_TYPES = ("epsilon", "x_start", "v")
    LOSS_TYPES = ("mse", "huber")
    VAR_TYPES = ("fixed_small", "fixed_large", "learned_range")

    def __init__(self, schedule: NoiseSchedule, cfg: DictConfig) -> None:
        self.schedule = schedule
        self.T = schedule.timesteps
        self.num_timesteps = self.T  # alias used by trainer / sampler code

        self.prediction_type: str = str(cfg.get("prediction_type", "epsilon"))
        self.loss_type: str = str(cfg.get("loss_type", "mse"))
        self.clip_denoised: bool = bool(cfg.get("clip_denoised", True))
        self.model_var_type: str = str(cfg.get("model_var_type", "fixed_small"))

        if self.prediction_type not in self.PREDICTION_TYPES:
            raise ValueError(
                f"Unknown prediction_type '{self.prediction_type}'. "
                f"Choose from {self.PREDICTION_TYPES}."
            )
        if self.loss_type not in self.LOSS_TYPES:
            raise ValueError(
                f"Unknown loss_type '{self.loss_type}'. "
                f"Choose from {self.LOSS_TYPES}."
            )

    # ------------------------------------------------------------------
    # Forward process delegation
    # ------------------------------------------------------------------

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Delegate forward-process sampling to the noise schedule."""
        return self.schedule.q_sample(x_start, t, noise=noise)

    # ------------------------------------------------------------------
    # Training interface
    # ------------------------------------------------------------------

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the diffusion training loss for a batch.

        Samples a random noise ``ε``, constructs ``x_t`` via the forward
        process, runs the model to predict the target, and computes the
        MSE (or Huber) loss.

        Parameters
        ----------
        model : nn.Module
            Denoising network; called as
            ``model(x_noisy, t, condition, task_id, text_embed)``.
        x_start : torch.Tensor
            Clean images x_0 of shape ``(B, C, H, W)``, normalised to [-1, 1].
        t : torch.Tensor
            Uniformly sampled integer timesteps of shape ``(B,)``.
        condition : torch.Tensor, optional
            Degraded/input image concatenated channel-wise with x_noisy.
            Shape ``(B, C, H, W)``. Used in Palette / SR3 style conditioning.
        task_id : torch.Tensor, optional
            Task indices of shape ``(B,)`` for task-embedding conditioning.
        text_embed : torch.Tensor, optional
            Pre-encoded text embeddings of shape ``(B, seq_len, embed_dim)``
            for prompt conditioning (Extension 4).

        Returns
        -------
        dict[str, torch.Tensor]
            - ``"loss"``   : scalar mean loss for backprop.
            - ``"loss_per_sample"`` : per-sample losses, shape ``(B,)``.
            - ``"noise"``  : the true noise ε used, shape ``(B, C, H, W)``.
            - ``"x_t"``    : the noisy image x_t, shape ``(B, C, H, W)``.
            - ``"pred"``   : raw model output, shape ``(B, C, H, W)``.
        """
        noise = torch.randn_like(x_start)

        # ── Forward process: x_0 → x_t ─────────────────────────────────────
        x_t = self.schedule.q_sample(x_start, t, noise=noise)

        # ── Model input: optionally concatenate condition image ─────────────
        # Following Palette (Saharia 2022): stack [condition, x_t] on channel dim
        model_input = (
            torch.cat([condition, x_t], dim=1)
            if condition is not None
            else x_t
        )

        # ── Model prediction ────────────────────────────────────────────────
        pred = model(model_input, t, task_id=task_id, text_embed=text_embed)

        # ── Determine target based on prediction type ───────────────────────
        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "x_start":
            target = x_start
        elif self.prediction_type == "v":
            # v-prediction: v_t = sqrt(ᾱ_t)*ε - sqrt(1-ᾱ_t)*x_0
            # Reference: Salimans & Ho, 2022; Progressive Distillation
            sqrt_ac = _extract(
                self.schedule.sqrt_alphas_cumprod, t, x_start.shape
            )
            sqrt_1mac = _extract(
                self.schedule.sqrt_one_minus_alphas_cumprod, t, x_start.shape
            )
            target = sqrt_ac * noise - sqrt_1mac * x_start
        else:
            raise NotImplementedError(self.prediction_type)

        # ── Loss computation ─────────────────────────────────────────────────
        loss_per_sample = self._loss_fn(pred, target)  # (B,)
        loss = loss_per_sample.mean()

        return {
            "loss": loss,
            "loss_per_sample": loss_per_sample.detach(),
            "noise": noise.detach(),
            "x_t": x_t.detach(),
            "pred": pred.detach(),
        }

    # ------------------------------------------------------------------
    # Reverse process
    # ------------------------------------------------------------------

    def predict_x_start_from_pred(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        pred: torch.Tensor,
    ) -> torch.Tensor:
        """Recover the predicted x_0 from the raw model output.

        Handles all three prediction types.

        Parameters
        ----------
        x_t : torch.Tensor
            Noisy image at timestep t, shape ``(B, C, H, W)``.
        t : torch.Tensor
            Current timestep indices, shape ``(B,)``.
        pred : torch.Tensor
            Raw model output (ε, x_0, or v), shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Predicted clean image x̂_0, shape ``(B, C, H, W)``.
        """
        if self.prediction_type == "epsilon":
            # x̂_0 = (x_t - sqrt(1-ᾱ_t)*ε_θ) / sqrt(ᾱ_t)
            sqrt_recip_ac = _extract(
                self.schedule.sqrt_recip_alphas_cumprod, t, x_t.shape
            )
            sqrt_recipm1_ac = _extract(
                self.schedule.sqrt_recipm1_alphas_cumprod, t, x_t.shape
            )
            return sqrt_recip_ac * x_t - sqrt_recipm1_ac * pred

        if self.prediction_type == "x_start":
            return pred

        if self.prediction_type == "v":
            # x̂_0 = sqrt(ᾱ_t)*x_t - sqrt(1-ᾱ_t)*v
            sqrt_ac = _extract(
                self.schedule.sqrt_alphas_cumprod, t, x_t.shape
            )
            sqrt_1mac = _extract(
                self.schedule.sqrt_one_minus_alphas_cumprod, t, x_t.shape
            )
            return sqrt_ac * x_t - sqrt_1mac * pred

        raise NotImplementedError(self.prediction_type)

    def q_posterior_mean_variance(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute mean and variance of the posterior q(x_{t-1} | x_t, x_0).

        Equation (7) from Ho et al. (2020)::

            μ̃_t = coef1 * x_0 + coef2 * x_t

        Parameters
        ----------
        x_start : torch.Tensor
            Predicted or true clean image x_0, shape ``(B, C, H, W)``.
        x_t : torch.Tensor
            Noisy image at time t, shape ``(B, C, H, W)``.
        t : torch.Tensor
            Timestep indices, shape ``(B,)``.

        Returns
        -------
        posterior_mean : torch.Tensor
            Shape ``(B, C, H, W)``.
        posterior_variance : torch.Tensor
            Shape ``(B, C, H, W)``.
        posterior_log_variance_clipped : torch.Tensor
            Shape ``(B, C, H, W)``.
        """
        coef1 = _extract(self.schedule.posterior_mean_coef1, t, x_t.shape)
        coef2 = _extract(self.schedule.posterior_mean_coef2, t, x_t.shape)
        mean = coef1 * x_start + coef2 * x_t

        variance = _extract(self.schedule.posterior_variance, t, x_t.shape)
        log_variance = _extract(
            self.schedule.posterior_log_variance_clipped, t, x_t.shape
        )
        return mean, variance, log_variance

    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute predicted mean and variance of p(x_{t-1} | x_t).

        Parameters
        ----------
        model : nn.Module
            Denoising UNet.
        x_t : torch.Tensor
            Noisy image at timestep t, shape ``(B, C, H, W)``.
        t : torch.Tensor
            Timestep indices, shape ``(B,)``.
        condition : torch.Tensor, optional
            Conditioning image for stacking, shape ``(B, C, H, W)``.
        task_id : torch.Tensor, optional
            Task indices, shape ``(B,)``.
        text_embed : torch.Tensor, optional
            Text embeddings, shape ``(B, L, D)``.

        Returns
        -------
        dict[str, torch.Tensor]
            Keys: ``"mean"``, ``"variance"``, ``"log_variance"``,
            ``"pred_x_start"``.
        """
        model_input = (
            torch.cat([condition, x_t], dim=1)
            if condition is not None
            else x_t
        )

        with torch.no_grad():
            pred = model(model_input, t, task_id=task_id, text_embed=text_embed)

        # ── Predict x_0 ──────────────────────────────────────────────────────
        pred_x_start = self.predict_x_start_from_pred(x_t, t, pred)

        if self.clip_denoised:
            pred_x_start = pred_x_start.clamp(-1.0, 1.0)

        # ── Posterior mean and variance ──────────────────────────────────────
        if self.model_var_type == "fixed_small":
            model_variance = _extract(
                self.schedule.posterior_variance, t, x_t.shape
            )
            model_log_variance = _extract(
                self.schedule.posterior_log_variance_clipped, t, x_t.shape
            )
        elif self.model_var_type == "fixed_large":
            model_variance = _extract(self.schedule.betas, t, x_t.shape)
            model_log_variance = torch.log(
                _extract(self.schedule.betas, t, x_t.shape).clamp(min=1e-20)
            )
        else:
            raise NotImplementedError(
                f"model_var_type='{self.model_var_type}' not yet supported. "
                "Use 'fixed_small' or 'fixed_large'."
            )

        mean, _, _ = self.q_posterior_mean_variance(pred_x_start, x_t, t)

        return {
            "mean": mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_x_start": pred_x_start,
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _loss_fn(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample mean MSE or Huber loss (averaged over C, H, W).

        Parameters
        ----------
        pred : torch.Tensor
            Model output, shape ``(B, C, H, W)``.
        target : torch.Tensor
            Target tensor, shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Per-sample loss, shape ``(B,)``.
        """
        if self.loss_type == "mse":
            loss = (pred - target).pow(2).flatten(1).mean(dim=1)
        elif self.loss_type == "huber":
            loss = torch.nn.functional.huber_loss(
                pred, target, reduction="none", delta=1.0
            ).flatten(1).mean(dim=1)
        else:
            raise NotImplementedError(self.loss_type)
        return loss

    def __repr__(self) -> str:
        return (
            f"GaussianDiffusion("
            f"T={self.T}, "
            f"prediction_type='{self.prediction_type}', "
            f"loss_type='{self.loss_type}', "
            f"clip_denoised={self.clip_denoised})"
        )
