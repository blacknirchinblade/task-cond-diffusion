"""
taskcond_diffusion.models.unet.blocks
=======================================
Core building blocks for the task-conditioned UNet diffusion model.

- :class:`ResBlock`    – Residual block with AdaGN conditioning.
- :class:`Downsample`  – 2× average-pool or strided convolution.
- :class:`Upsample`    – 2× nearest-neighbour + conv.

References
----------
- ADM UNet (Dhariwal & Nichol, NeurIPS 2021): ResBlock design and
  AdaGN scale+shift conditioning. arXiv:2105.05233
- Improved DDPM (Nichol & Dhariwal, ICML 2021): use_scale_shift_norm
  and GroupNorm details. arXiv:2102.09672
- Palette (Saharia et al., SIGGRAPH 2022): block structure and
  conditioning details. arXiv:2111.05826

Public API::

    from taskcond_diffusion.models.unet.blocks import (
        ResBlock,
        Downsample,
        Upsample,
    )
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _norm(channels: int) -> nn.GroupNorm:
    """GroupNorm with the largest valid group count ≤ 32 for *channels*.

    Finds the largest divisor of *channels* that is ≤ 32, so the norm
    works for any channel count (including non-standard sizes arising
    from skip-connection concatenation in the UNet decoder).
    """
    for ng in range(min(32, channels), 0, -1):
        if channels % ng == 0:
            return nn.GroupNorm(num_groups=ng, num_channels=channels, eps=1e-6)
    return nn.GroupNorm(num_groups=1, num_channels=channels, eps=1e-6)


# ---------------------------------------------------------------------------
# ResBlock
# ---------------------------------------------------------------------------

class ResBlock(nn.Module):
    """Residual block with adaptive group normalisation (AdaGN) conditioning.

    The conditioning vector (time + task embeddings) is projected to
    ``2 * out_channels`` scale+shift parameters that modulate the
    intermediate GroupNorm activation (DDPM++ / ADM style).

    Architecture::

        x ──────────────────────────────────── skip_conv ──►─┐
        │                                                     │
        GN → SiLU → Conv2d                                   │
        │                                                     │
        [+ AdaGN(cond_embed) → scale, shift]                  │
        │                                                     │
        GN → (1 + scale) * x + shift → SiLU → Dropout        │
        → Conv2d ────────────────────────────────────────────►+

    Parameters
    ----------
    in_channels : int
        Input channel width.
    out_channels : int
        Output channel width.
    cond_embed_dim : int
        Dimensionality of the combined conditioning vector
        (time + task; injected via AdaGN).
    dropout : float
        Dropout probability before the second convolution.
    use_scale_shift_norm : bool
        If True, use AdaGN scale+shift (recommended).
        If False, add conditioning directly (older DDPM style).
    use_checkpoint : bool
        Use gradient checkpointing to trade compute for VRAM.

    Example
    -------
    >>> blk = ResBlock(in_channels=128, out_channels=256, cond_embed_dim=512)
    >>> x = torch.randn(2, 128, 32, 32)
    >>> c = torch.randn(2, 512)
    >>> out = blk(x, c)
    >>> out.shape
    torch.Size([2, 256, 32, 32])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_embed_dim: int,
        dropout: float = 0.0,
        use_scale_shift_norm: bool = True,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_scale_shift_norm = use_scale_shift_norm
        self.use_checkpoint = use_checkpoint

        # ── Pre-activation branch ────────────────────────────────────────────
        self.in_layers = nn.Sequential(
            _norm(in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )

        # ── Conditioning projection ──────────────────────────────────────────
        # Projects cond_embed → 2*out_channels (scale + shift) or out_channels
        cond_out = out_channels * 2 if use_scale_shift_norm else out_channels
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_embed_dim, cond_out),
        )

        # ── Post-activation branch ───────────────────────────────────────────
        self.out_layers = nn.Sequential(
            _norm(out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )

        # Zero-init the final conv to preserve the skip connection at init
        nn.init.zeros_(self.out_layers[-1].weight)
        nn.init.zeros_(self.out_layers[-1].bias)

        # ── Skip projection ──────────────────────────────────────────────────
        self.skip_conv: nn.Module
        if in_channels == out_channels:
            self.skip_conv = nn.Identity()
        else:
            self.skip_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        cond_embed: torch.Tensor,
    ) -> torch.Tensor:
        """Apply ResBlock with conditioning.

        Parameters
        ----------
        x : torch.Tensor
            Input feature map, shape ``(B, in_channels, H, W)``.
        cond_embed : torch.Tensor
            Combined time+task conditioning, shape ``(B, cond_embed_dim)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, out_channels, H, W)``.
        """
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, cond_embed, use_reentrant=False
            )
        return self._forward(x, cond_embed)

    def _forward(
        self,
        x: torch.Tensor,
        cond_embed: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_layers(x)                        # (B, out_ch, H, W)
        emb = self.emb_layers(cond_embed)             # (B, 2*out_ch) or (B, out_ch)
        emb = emb[:, :, None, None]                   # (B, *, 1, 1) for broadcasting

        if self.use_scale_shift_norm:
            # AdaGN: apply norm, then modulate with scale + shift
            scale, shift = emb.chunk(2, dim=1)        # each (B, out_ch, 1, 1)
            # Apply the GroupNorm manually (first layer of out_layers)
            h = self.out_layers[0](h)                 # GroupNorm
            h = h * (1.0 + scale) + shift             # AdaGN modulation
            h = self.out_layers[1](h)                 # SiLU
            h = self.out_layers[2](h)                 # Dropout
            h = self.out_layers[3](h)                 # Conv2d
        else:
            h = h + emb
            h = self.out_layers(h)

        return self.skip_conv(x) + h

    def __repr__(self) -> str:
        return (
            f"ResBlock("
            f"{self.in_channels}→{self.out_channels}, "
            f"adagn={self.use_scale_shift_norm})"
        )


# ---------------------------------------------------------------------------
# Downsample / Upsample
# ---------------------------------------------------------------------------

class Downsample(nn.Module):
    """2× spatial downsampling via strided convolution.

    Uses a ``3×3`` convolution with stride 2 for learnable downsampling
    (preferred over average pooling in ADM).

    Parameters
    ----------
    channels : int
        Number of input/output channels.

    Reference: ADM (Dhariwal & Nichol, NeurIPS 2021). arXiv:2105.05233

    Example
    -------
    >>> ds = Downsample(128)
    >>> x = torch.randn(2, 128, 32, 32)
    >>> ds(x).shape
    torch.Size([2, 128, 16, 16])
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)

    def __repr__(self) -> str:
        return f"Downsample(ch={self.channels})"


class Upsample(nn.Module):
    """2× spatial upsampling via nearest-neighbour + ``3×3`` conv.

    Nearest-neighbour avoids checkerboard artifacts from
    transposed convolutions.

    Parameters
    ----------
    channels : int
        Number of input/output channels.

    Reference: ADM (Dhariwal & Nichol, NeurIPS 2021). arXiv:2105.05233

    Example
    -------
    >>> us = Upsample(128)
    >>> x = torch.randn(2, 128, 16, 16)
    >>> us(x).shape
    torch.Size([2, 128, 32, 32])
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)

    def __repr__(self) -> str:
        return f"Upsample(ch={self.channels})"
