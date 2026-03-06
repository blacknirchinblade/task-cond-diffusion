"""
taskcond_diffusion.diffusion.schedule
======================================
Beta-noise schedules for the forward Gaussian diffusion process.

Implements linear and cosine noise schedules as described in:

    - Ho et al., "Denoising Diffusion Probabilistic Models",
      NeurIPS 2020. arXiv:2006.11239
    - Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models",
      NeurIPS 2021. arXiv:2102.09672
    - Saharia et al., "Palette: Image-to-Image Diffusion Models",
      SIGGRAPH 2022. arXiv:2111.05826

Math Reference
--------------
Forward process::

    q(x_t | x_{t-1}) = N(x_t; sqrt(1-β_t) * x_{t-1}, β_t * I)

    q(x_t | x_0)     = N(x_t; sqrt(ᾱ_t) * x_0, (1-ᾱ_t) * I)

where ᾱ_t = prod_{s=1}^{t} α_s and α_t = 1 - β_t.

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.create({"schedule": "cosine", "timesteps": 1000, "cosine_s": 8e-3})
>>> sched = NoiseSchedule(cfg)
>>> sched.betas.shape
torch.Size([1000])
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from omegaconf import DictConfig


class NoiseSchedule:
    """Precomputed noise schedule for the Gaussian diffusion forward process.

    All computed tensors are stored as CPU buffers. Use ``.to(device)`` to
    move them to GPU when indexing inside a training loop.

    Parameters
    ----------
    cfg : DictConfig
        Must contain:

        - ``schedule``   : ``"linear"`` | ``"cosine"`` | ``"sqrt"``
        - ``timesteps``  : int, total diffusion steps T (default 1000)
        - ``beta_start`` : float, β₁ for linear schedule (default 1e-4)
        - ``beta_end``   : float, β_T for linear schedule (default 2e-2)
        - ``cosine_s``   : float, offset s for cosine schedule (default 8e-3)
    """

    SCHEDULES = ("linear", "cosine", "sqrt")

    def __init__(self, cfg: DictConfig) -> None:
        self.timesteps: int = int(cfg.timesteps)
        schedule: str = str(cfg.schedule).lower()

        if schedule not in self.SCHEDULES:
            raise ValueError(
                f"Unknown schedule '{schedule}'. "
                f"Choose from {self.SCHEDULES}."
            )

        betas = self._build_betas(schedule, cfg)
        self._register(betas)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_betas(
        self,
        schedule: str,
        cfg: DictConfig,
    ) -> torch.Tensor:
        """Return a 1-D tensor of shape ``(T,)`` with β values in (0, 1).

        Parameters
        ----------
        schedule : str
            One of ``"linear"``, ``"cosine"``, ``"sqrt"``.
        cfg : DictConfig
            Full schedule config node.

        Returns
        -------
        torch.Tensor
            Beta values of shape ``(T,)``, dtype ``float64`` before
            being clipped and stored as ``float32``.
        """
        T = self.timesteps

        if schedule == "linear":
            # Ho et al. (2020): β₁=1e-4 → β_T=2e-2 uniformly spaced.
            beta_start: float = float(cfg.get("beta_start", 1e-4))
            beta_end: float = float(cfg.get("beta_end", 2e-2))
            return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)

        if schedule == "cosine":
            # Nichol & Dhariwal (2021): cosine schedule avoids extreme noise
            # at the end of the process, important for high-resolution tasks.
            #
            #   f(t) = cos^2( (t/T + s) / (1 + s) * π/2 )
            #   ᾱ_t  = f(t) / f(0)
            #   β_t  = 1 - ᾱ_t / ᾱ_{t-1},  clipped to 0.999
            s: float = float(cfg.get("cosine_s", 8e-3))
            steps = T + 1
            t = torch.linspace(0, T, steps, dtype=torch.float64)
            f = torch.cos(((t / T) + s) / (1.0 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = f / f[0]
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return betas.clamp(0.0, 0.999)

        if schedule == "sqrt":
            # Sqrt schedule: β_t = 1 - sqrt(1 - t/T).
            # Lower β values early, used in some SR models.
            t = torch.arange(1, T + 1, dtype=torch.float64)
            alphas_cumprod = 1.0 - torch.sqrt(t / T)
            alphas_cumprod = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod])
            betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return betas.clamp(0.0, 0.999)

        raise NotImplementedError  # unreachable

    def _register(self, betas: torch.Tensor) -> None:
        """Precompute and store all derived quantities from β values.

        Following the notation of Ho et al. (2020) and the Palette
        implementation (Saharia et al., 2022):

        Stored attributes (all ``float32``, shape ``(T,)``)::

            betas                          β_t
            alphas                         α_t = 1 - β_t
            alphas_cumprod                 ᾱ_t = ∏ᵢ αᵢ
            alphas_cumprod_prev            ᾱ_{t-1}, with ᾱ_0 = 1
            sqrt_alphas_cumprod            √ᾱ_t
            sqrt_one_minus_alphas_cumprod  √(1 - ᾱ_t)
            log_one_minus_alphas_cumprod   log(1 - ᾱ_t)
            sqrt_recip_alphas_cumprod      1 / √ᾱ_t
            sqrt_recipm1_alphas_cumprod    √(1/ᾱ_t - 1)
            posterior_variance             β̃_t = β_t*(1-ᾱ_{t-1})/(1-ᾱ_t)
            posterior_log_variance_clipped log β̃_t, clipped to avoid -∞ at t=0
            posterior_mean_coef1           √ᾱ_{t-1}*β_t / (1-ᾱ_t)
            posterior_mean_coef2           √α_t*(1-ᾱ_{t-1}) / (1-ᾱ_t)
        """
        betas = betas.float()

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]]
        )

        # ── Forward process scalars ─────────────────────────────────────────
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev

        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - alphas_cumprod)

        # ── Reverse process scalars ─────────────────────────────────────────
        self.sqrt_recip_alphas_cumprod = torch.rsqrt(alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1.0)

        # ── Posterior q(x_{t-1} | x_t, x_0) ──────────────────────────────
        # Eq.(7) in Ho et al. (2020)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.posterior_variance = posterior_variance
        # Clamp log to avoid log(0) at t=0 where posterior_variance[0]=0
        self.posterior_log_variance_clipped = torch.log(
            posterior_variance.clamp(min=1e-20)
        )
        self.posterior_mean_coef1 = (
            torch.sqrt(alphas_cumprod_prev) * betas / (1.0 - alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            torch.sqrt(alphas) * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def to(self, device: torch.device | str) -> "NoiseSchedule":
        """Move all schedule tensors to ``device`` in-place.

        Parameters
        ----------
        device : torch.device or str
            Target device (e.g. ``"cuda:0"``).

        Returns
        -------
        NoiseSchedule
            self (for chaining).

        Example
        -------
        >>> sched = NoiseSchedule(cfg).to("cuda")
        """
        for attr in vars(self):
            val = getattr(self, attr)
            if isinstance(val, torch.Tensor):
                setattr(self, attr, val.to(device))
        return self

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample from the forward process q(x_t | x_0).

        Applies the closed-form marginal::

            x_t = sqrt(ᾱ_t) * x_0  +  sqrt(1 - ᾱ_t) * ε,   ε ~ N(0, I)

        Parameters
        ----------
        x_start : torch.Tensor
            Clean image x_0 of shape ``(B, C, H, W)``.
        t : torch.Tensor
            Integer timestep indices of shape ``(B,)``.
        noise : torch.Tensor, optional
            Pre-sampled noise of shape ``(B, C, H, W)``.
            If ``None``, sampled from N(0, I).

        Returns
        -------
        torch.Tensor
            Noisy image x_t of shape ``(B, C, H, W)``.
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_ac = _extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_1mac = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ac * x_start + sqrt_1mac * noise

    def __repr__(self) -> str:
        return (
            f"NoiseSchedule("
            f"timesteps={self.timesteps}, "
            f"β_min={self.betas.min():.2e}, "
            f"β_max={self.betas.max():.2e})"
        )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _extract(
    arr: torch.Tensor,
    timesteps: torch.Tensor,
    broadcast_shape: tuple[int, ...],
) -> torch.Tensor:
    """Gather schedule values at given timesteps and broadcast.

    Parameters
    ----------
    arr : torch.Tensor
        1-D schedule array of shape ``(T,)``.
    timesteps : torch.Tensor
        Integer indices of shape ``(B,)``.
    broadcast_shape : tuple[int, ...]
        Target shape for broadcasting, typically ``(B, C, H, W)``.

    Returns
    -------
    torch.Tensor
        Values gathered from ``arr`` at ``timesteps``, reshaped to
        ``(B, 1, 1, 1)`` for broadcasting over spatial dimensions.
    """
    out = arr.gather(0, timesteps.long())
    while out.ndim < len(broadcast_shape):
        out = out.unsqueeze(-1)
    return out.expand(broadcast_shape)
