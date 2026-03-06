"""
taskcond_diffusion.models.unet.embeddings
==========================================
Sinusoidal timestep embedding and time-embedding MLP.

Identical in spirit to Palette (Saharia et al., SIGGRAPH 2022) and the
ADM UNet (Dhariwal & Nichol, NeurIPS 2021).

References
----------
- DDPM (Ho et al., NeurIPS 2020): sinusoidal embedding for diffusion
  time-steps. arXiv:2006.11239
- Palette (Saharia et al., SIGGRAPH 2022): time+task conditioning via
  sinusoidal embeddings. arXiv:2111.05826
- Tensor2Tensor (Vaswani et al., 2017): original sinusoidal PE.

Public API::

    from taskcond_diffusion.models.unet.embeddings import (
        SinusoidalTimeEmbedding,
        TimeEmbeddingMLP,
    )
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Fixed sinusoidal time-step embedding (no learned parameters).

    Maps a scalar time-step ``t ∈ {1, …, T}`` to a
    ``(B, dim)`` embedding vector identical to the Transformer PE
    formula used in DDPM and Palette.

    Formula (each pair of dimensions)::

        emb[i*2]   = sin(t / 10000^(2i / dim))
        emb[i*2+1] = cos(t / 10000^(2i / dim))

    Parameters
    ----------
    dim : int
        Output embedding dimensionality.  Must be even.

    Example
    -------
    >>> emb = SinusoidalTimeEmbedding(dim=128)
    >>> t = torch.randint(1, 1000, (8,))
    >>> out = emb(t)
    >>> out.shape
    torch.Size([8, 128])
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        assert dim % 2 == 0, f"SinusoidalTimeEmbedding: dim must be even, got {dim}."
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Compute sinusoidal embeddings.

        Parameters
        ----------
        t : torch.Tensor
            Integer time-steps of shape ``(B,)``.

        Returns
        -------
        torch.Tensor
            Embedding of shape ``(B, dim)``.
        """
        device = t.device
        half = self.dim // 2
        # log-spaced frequencies: 1/10000^(2i/dim) = exp(-log(10000) * 2i/dim)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None, :]   # (B, half)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)

    def __repr__(self) -> str:
        return f"SinusoidalTimeEmbedding(dim={self.dim})"


class TimeEmbeddingMLP(nn.Module):
    """Two-layer MLP that projects sinusoidal embeddings to the UNet's
    conditioning dimension.

    Architecture::

        linear_1 → SiLU → linear_2

    Parameters
    ----------
    in_dim : int
        Input dimension (output of :class:`SinusoidalTimeEmbedding`).
    out_dim : int
        Output dimension (typically ``4 × base_channels``).  This is the
        shared conditioning vector injected into every ResBlock via AdaGN.

    Reference: Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826

    Example
    -------
    >>> mlp = TimeEmbeddingMLP(in_dim=128, out_dim=512)
    >>> raw = torch.randn(8, 128)
    >>> out = mlp(raw)
    >>> out.shape
    torch.Size([8, 512])
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project time embedding.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, in_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, out_dim)``.
        """
        return self.net(x)

    def __repr__(self) -> str:
        return (
            f"TimeEmbeddingMLP("
            f"in={self.net[0].in_features}, "
            f"out={self.net[2].out_features})"
        )
