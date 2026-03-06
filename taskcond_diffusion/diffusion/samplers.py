"""
taskcond_diffusion.diffusion.samplers
=======================================
Reverse-process samplers: DDPM ancestral and DDIM deterministic.

References
----------
- Ho et al., "Denoising Diffusion Probabilistic Models",
  NeurIPS 2020. arXiv:2006.11239  [DDPM]
- Song et al., "Denoising Diffusion Implicit Models",
  ICLR 2021. arXiv:2010.02502  [DDIM]
- Lu et al., "DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic
  Model Sampling in Around 10 Steps",
  NeurIPS 2022. arXiv:2206.00927  [DPM step-count guidance]

DDPM vs DDIM
------------
DDPM is a *stochastic* Markov chain; each step adds random noise, requiring
T=1000 denoising steps for good quality.

DDIM re-parameterises the reverse process as a *non-Markovian* ODE that
produces the same marginal distributions. Setting η=0 makes it
deterministic and allows 10–200 steps with minimal quality loss.

    DDIM update rule::

        x_{t-1} = sqrt(ᾱ_{t-1}) * x̂_0
                + sqrt(1-ᾱ_{t-1}-σ_t²) * ε_θ(x_t, t)
                + σ_t * z

    where σ_t = η * sqrt( (1-ᾱ_{t-1})/(1-ᾱ_t) * β_t )
    and z ~ N(0,I) (z=0 when η=0 → deterministic).

Example
-------
>>> sampler = DDIMSampler(diffusion, cfg)
>>> x0_pred = sampler.sample(model, shape=(4,3,256,256),
...                          condition=degraded, task_id=task_ids,
...                          num_steps=200, eta=0.0, device="cuda")
"""

from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig
from tqdm.auto import tqdm

from taskcond_diffusion.diffusion.gaussian_diffusion import GaussianDiffusion
from taskcond_diffusion.diffusion.schedule import _extract


class DDPMSampler:
    """Standard DDPM ancestral sampler.

    Runs the full T-step reverse chain. Typically T=1000.
    Mainly used as the reference baseline for quality comparison.

    Parameters
    ----------
    diffusion : GaussianDiffusion
        Diffusion process (contains schedule and prediction type).
    cfg : DictConfig
        Sampler config node. No required keys; uses diffusion.T for steps.

    Example
    -------
    >>> sampler = DDPMSampler(diffusion, cfg)
    >>> x0 = sampler.sample(model, (1,3,256,256), condition=cond,
    ...                     task_id=tid, device="cuda", show_progress=True)
    """

    def __init__(self, diffusion: GaussianDiffusion, cfg: DictConfig) -> None:
        self.diffusion = diffusion
        self.T = diffusion.T

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        condition: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
        device: torch.device | str = "cuda",
        show_progress: bool = False,
    ) -> torch.Tensor:
        """Run the full DDPM reverse chain from x_T ~ N(0,I) to x_0.

        Parameters
        ----------
        model : nn.Module
            Denoising network.
        shape : tuple[int, ...]
            Output tensor shape, typically ``(B, C, H, W)``.
        condition : torch.Tensor, optional
            Conditioning (degraded) image, shape ``(B, C, H, W)``.
        task_id : torch.Tensor, optional
            Task indices, shape ``(B,)``.
        text_embed : torch.Tensor, optional
            Text embeddings, shape ``(B, L, D)``.
        device : str or torch.device
            Inference device.
        show_progress : bool
            Show ``tqdm`` progress bar over timesteps.

        Returns
        -------
        torch.Tensor
            Denoised image x_0, shape ``(B, C, H, W)``, range [-1, 1].
        """
        x = torch.randn(shape, device=device)

        timesteps = list(reversed(range(self.T)))
        loop = tqdm(timesteps, desc="DDPM sampling", leave=False) if show_progress else timesteps

        for step in loop:
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)

            out = self.diffusion.p_mean_variance(
                model, x, t,
                condition=condition,
                task_id=task_id,
                text_embed=text_embed,
            )

            # Add noise unless t==0 (final step is deterministic)
            noise = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
            x = out["mean"] + (0.5 * out["log_variance"]).exp() * noise

        return x

    def __repr__(self) -> str:
        return f"DDPMSampler(T={self.T})"


class DDIMSampler:
    """DDIM sampler: fast deterministic reverse-process sampling.

    Reduces inference from T=1000 → as few as 50 steps with η=0.
    At η=1.0 it recovers the original DDPM stochastic sampler.

    Parameters
    ----------
    diffusion : GaussianDiffusion
        Diffusion process.
    cfg : DictConfig
        Must contain:

        - ``sampling_timesteps`` : int, number of DDIM steps (default 200)
        - ``ddim_eta``           : float, stochasticity ∈ [0, 1] (default 0.0)
        - ``ddim_discretize``    : ``"uniform"`` | ``"quad"``  (default ``"uniform"``)
          Timestep-spacing strategy.

    Example
    -------
    >>> sampler = DDIMSampler(diffusion, cfg)
    >>> x0 = sampler.sample(model, (4,3,256,256), condition=cond,
    ...                     task_id=tid, device="cuda")
    """

    def __init__(self, diffusion: GaussianDiffusion, cfg: DictConfig) -> None:
        self.diffusion = diffusion
        self.T = diffusion.T
        self.sampling_timesteps: int = int(cfg.get("sampling_timesteps", 200))
        self.eta: float = float(cfg.get("ddim_eta", 0.0))
        self.discretize: str = str(cfg.get("ddim_discretize", "uniform"))

        if self.sampling_timesteps > self.T:
            raise ValueError(
                f"sampling_timesteps ({self.sampling_timesteps}) cannot exceed "
                f"total timesteps T ({self.T})."
            )

    def _get_timestep_sequence(self) -> list[int]:
        """Build the sub-sequence of timesteps used for DDIM.

        Returns
        -------
        list[int]
            Descending sequence of length ``sampling_timesteps``,
            drawn from [0, T-1].
        """
        if self.discretize == "uniform":
            step_size = self.T // self.sampling_timesteps
            steps = list(range(0, self.T, step_size))[:self.sampling_timesteps]
        elif self.discretize == "quad":
            # Quadratic spacing concentrates steps at low noise (fine details)
            steps = (
                (torch.linspace(0, (self.T * 0.9) ** 0.5, self.sampling_timesteps) ** 2)
                .long()
                .tolist()
            )
        else:
            raise ValueError(
                f"Unknown ddim_discretize='{self.discretize}'. "
                "Use 'uniform' or 'quad'."
            )
        return list(reversed(steps))

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        condition: torch.Tensor | None = None,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
        device: torch.device | str = "cuda",
        show_progress: bool = False,
        eta: float | None = None,
    ) -> torch.Tensor:
        """Run the DDIM reverse process.

        Parameters
        ----------
        model : nn.Module
            Denoising network.
        shape : tuple[int, ...]
            Output tensor shape, typically ``(B, C, H, W)``.
        condition : torch.Tensor, optional
            Conditioning (degraded) image, shape ``(B, C, H, W)``.
        task_id : torch.Tensor, optional
            Task indices, shape ``(B,)``.
        text_embed : torch.Tensor, optional
            Text embeddings, shape ``(B, L, D)``.
        device : str or torch.device
            Inference device.
        show_progress : bool
            Show ``tqdm`` progress bar.
        eta : float, optional
            Override instance ``self.eta`` for this call.
            0.0 = fully deterministic; 1.0 = DDPM-like stochastic.

        Returns
        -------
        torch.Tensor
            Predicted x_0, shape ``(B, C, H, W)``, range [-1, 1].
        """
        eta = self.eta if eta is None else eta
        sched = self.diffusion.schedule

        alphas_cumprod = sched.alphas_cumprod.to(device)

        x = torch.randn(shape, device=device)
        B = shape[0]

        timestep_seq = self._get_timestep_sequence()
        # Build (t, t_prev) pairs
        step_pairs = list(
            zip(timestep_seq, [-1] + list(timestep_seq[:-1]))
        )

        loop = (
            tqdm(step_pairs, desc=f"DDIM sampling ({len(timestep_seq)} steps)", leave=False)
            if show_progress
            else step_pairs
        )

        for t_curr, t_prev in loop:
            t_batch = torch.full((B,), t_curr, device=device, dtype=torch.long)

            model_input = (
                torch.cat([condition, x], dim=1)
                if condition is not None
                else x
            )

            pred = model(
                model_input, t_batch,
                task_id=task_id,
                text_embed=text_embed,
            )

            # ── Recover x̂_0 from model output ──────────────────────────────
            pred_x0 = self.diffusion.predict_x_start_from_pred(x, t_batch, pred)
            if self.diffusion.clip_denoised:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

            # ── Recover ε from x̂_0 and x_t ─────────────────────────────────
            # Clamp denominator to prevent division-by-zero at large t
            ac_t = alphas_cumprod[t_curr].view(1, 1, 1, 1)
            denom = (1.0 - ac_t).clamp(min=1e-8).sqrt()
            eps = (x - ac_t.sqrt() * pred_x0) / denom

            # ── DDIM update ─────────────────────────────────────────────────
            if t_prev < 0:
                # Final step: return x̂_0 directly
                x = pred_x0
                continue

            ac_prev = alphas_cumprod[t_prev].view(1, 1, 1, 1)
            # Clamp sqrt arguments to prevent NaN from negative floating-point residuals
            ratio1 = ((1.0 - ac_prev) / (1.0 - ac_t).clamp(min=1e-8)).clamp(min=0.0)
            ratio2 = (1.0 - ac_t / ac_prev.clamp(min=1e-8)).clamp(min=0.0)
            sigma = eta * ratio1.sqrt() * ratio2.sqrt()

            noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)

            dir_term = (1.0 - ac_prev - sigma ** 2).clamp(min=0.0).sqrt()
            x = (
                ac_prev.sqrt() * pred_x0
                + dir_term * eps
                + sigma * noise
            )

        return x

    def __repr__(self) -> str:
        return (
            f"DDIMSampler("
            f"T={self.T}, "
            f"sampling_timesteps={self.sampling_timesteps}, "
            f"eta={self.eta}, "
            f"discretize='{self.discretize}')"
        )
