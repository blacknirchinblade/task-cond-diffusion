from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for diffusion timesteps.

    Produces fixed sinusoidal embeddings following the formulation in
    *Attention Is All You Need* (Vaswani et al., 2017).  Given a scalar
    timestep *t* the embedding vector is constructed as:

        PE(t, 2i)   = sin(t / 10000^{2i/d})
        PE(t, 2i+1) = cos(t / 10000^{2i/d})

    Args:
        dim: Dimensionality of the output embedding.  Must be even.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Embedding dimension must be even, got {dim}")
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        """Compute sinusoidal embeddings for the given timesteps.

        Args:
            t: Timestep tensor of shape ``(B,)``.

        Returns:
            Embedding tensor of shape ``(B, dim)``.
        """
        device = t.device
        half_dim = self.dim // 2
        exponent = -math.log(10000.0) * torch.arange(half_dim, device=device) / half_dim
        freqs = torch.exp(exponent)
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimestepMLP(nn.Module):
    """Two-layer MLP that maps a sinusoidal time embedding to a conditioning vector.

    Architecture::

        SinusoidalTimeEmbedding -> Linear -> SiLU -> Linear

    Args:
        time_embed_dim: Dimensionality of the sinusoidal input embedding.
        output_dim: Dimensionality of the output conditioning vector.
    """

    def __init__(self, time_embed_dim: int, output_dim: int) -> None:
        super().__init__()
        self.sinusoidal = SinusoidalTimeEmbedding(time_embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_embed_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """Map integer timesteps to a conditioning vector.

        Args:
            t: Timestep tensor of shape ``(B,)``.

        Returns:
            Conditioning vector of shape ``(B, output_dim)``.
        """
        return self.mlp(self.sinusoidal(t))
