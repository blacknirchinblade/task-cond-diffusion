"""
taskcond_diffusion.models.unet.attention
=========================================
Self-attention and optional cross-attention modules for the task-
conditioned UNet.

Applied at low-resolution feature maps (e.g. 16×16 and 8×8) to model
long-range spatial dependencies.

References
----------
- DDPM++ / ADM (Dhariwal & Nichol, NeurIPS 2021): QKV self-attention
  blocks and GroupNorm normalisation. arXiv:2105.05233
- Improved DDPM (Nichol & Dhariwal, ICML 2021): attention architecture
  details. arXiv:2102.09672
- DA-CLIP (Luo et al., ICLR 2024): cross-attention for text-to-image
  restoration. arXiv:2308.01571

Public API::

    from taskcond_diffusion.models.unet.attention import (
        SelfAttentionBlock,
        CrossAttentionBlock,
    )
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionBlock(nn.Module):
    """QKV multi-head self-attention over spatial feature maps.

    The feature map is first reshaped from ``(B, C, H, W)`` →
    ``(B, H*W, C)``, attended over the sequence dimension, then
    reshaped back.  Uses GroupNorm pre-normalisation (DDPM++ style).

    Parameters
    ----------
    channels : int
        Number of feature-map channels.
    num_heads : int
        Number of attention heads.  Must divide ``channels``.
    head_dim : int | None
        Dimension per head.  If ``None``, computed as
        ``channels // num_heads``.
    dropout : float
        Attention dropout probability.

    Reference: Dhariwal & Nichol, NeurIPS 2021. arXiv:2105.05233

    Example
    -------
    >>> blk = SelfAttentionBlock(channels=256, num_heads=4)
    >>> x = torch.randn(2, 256, 16, 16)
    >>> out = blk(x)
    >>> out.shape
    torch.Size([2, 256, 16, 16])
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 1,
        head_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim: int = head_dim if head_dim is not None else channels // num_heads

        if channels % num_heads != 0:
            raise ValueError(
                f"SelfAttentionBlock: channels ({channels}) must be "
                f"divisible by num_heads ({num_heads})."
            )

        self.norm = nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)
        inner_dim = self.num_heads * self.head_dim

        self.qkv = nn.Conv1d(channels, inner_dim * 3, kernel_size=1, bias=False)
        self.proj_out = nn.Conv1d(inner_dim, channels, kernel_size=1)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

        # Zero-init projection so residual is identity at start of training
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply QKV self-attention with residual connection.

        Parameters
        ----------
        x : torch.Tensor
            Shape ``(B, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Shape ``(B, C, H, W)``.
        """
        B, C, H, W = x.shape
        residual = x

        # GroupNorm + flatten spatial dims
        h = self.norm(x).view(B, C, H * W)       # (B, C, N)

        # QKV projection
        qkv = self.qkv(h)                          # (B, 3*inner, N)
        q, k, v = qkv.chunk(3, dim=1)             # each (B, inner, N)

        # Reshape to (B*heads, head_dim, N)
        def reshape_heads(t: torch.Tensor) -> torch.Tensor:
            return t.view(B, self.num_heads, self.head_dim, H * W).reshape(
                B * self.num_heads, self.head_dim, H * W
            )

        q, k, v = reshape_heads(q), reshape_heads(k), reshape_heads(v)

        # Scaled dot-product attention
        attn = torch.einsum("bdn,bdm->bnm", q * self.scale, k)  # (B*heads, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bnm,bdm->bdn", attn, v)             # (B*heads, head_dim, N)
        out = out.view(B, self.num_heads * self.head_dim, H * W)
        out = self.proj_out(out)                                  # (B, C, N)
        out = out.view(B, C, H, W)

        return residual + out

    def __repr__(self) -> str:
        return (
            f"SelfAttentionBlock("
            f"channels={self.channels}, "
            f"heads={self.num_heads}, "
            f"head_dim={self.head_dim})"
        )


class CrossAttentionBlock(nn.Module):
    """Multi-head cross-attention block for text-conditioned restoration.

    Allows spatial feature maps to attend to a sequence of text
    embeddings (e.g. from CLIP / InstructIR).  Used when
    ``model.conditioning.mode == "text_prompt"`` or ``"both"``.

    Architecture::

        Query ← feature map (normalised, projected)
        Key, Value ← text context (normalised, projected)
        Output ← attention output + residual

    Parameters
    ----------
    query_dim : int
        Feature-map channel dimension (Q).
    context_dim : int
        Text embedding dimension (K, V).
    num_heads : int
        Number of attention heads.
    head_dim : int
        Dimension per head.
    dropout : float
        Attention dropout probability.

    Reference: Rombach et al. (LDM, CVPR 2022); DA-CLIP (Luo et al.,
    ICLR 2024). arXiv:2308.01571

    Example
    -------
    >>> blk = CrossAttentionBlock(query_dim=256, context_dim=512, num_heads=4)
    >>> x = torch.randn(2, 256, 16, 16)
    >>> ctx = torch.randn(2, 77, 512)    # 77 CLIP tokens
    >>> out = blk(x, context=ctx)
    >>> out.shape
    torch.Size([2, 256, 16, 16])
    """

    def __init__(
        self,
        query_dim: int,
        context_dim: int = 512,
        num_heads: int = 4,
        head_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_dim = query_dim
        self.context_dim = context_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.scale = head_dim ** -0.5

        self.norm_q = nn.GroupNorm(32, query_dim, eps=1e-6)
        self.norm_k = nn.LayerNorm(context_dim)

        self.proj_q = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.proj_k = nn.Linear(context_dim, self.inner_dim, bias=False)
        self.proj_v = nn.Linear(context_dim, self.inner_dim, bias=False)
        self.proj_out = nn.Linear(self.inner_dim, query_dim)

        self.dropout = nn.Dropout(dropout)

        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply cross-attention.

        Parameters
        ----------
        x : torch.Tensor
            Spatial feature map, shape ``(B, C, H, W)``.
        context : torch.Tensor | None
            Text embedding sequence, shape ``(B, L, context_dim)``.
            If ``None``, falls back to self-attention (context = x).

        Returns
        -------
        torch.Tensor
            Shape ``(B, C, H, W)``.
        """
        B, C, H, W = x.shape
        residual = x

        # Normalise query (spatial features)
        h = self.norm_q(x).permute(0, 2, 3, 1).view(B, H * W, C)  # (B, N, C)

        # Normalise context (text tokens)
        if context is None:
            ctx = h
            self.norm_k(h)   # self-attention mode
        else:
            ctx = self.norm_k(context)             # (B, L, context_dim)

        q = self.proj_q(h)     # (B, N, inner)
        k = self.proj_k(ctx)   # (B, L, inner)
        v = self.proj_v(ctx)   # (B, L, inner)

        def split_heads(t: torch.Tensor, seq_len: int) -> torch.Tensor:
            return t.view(B, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            # → (B, heads, seq, head_dim)

        N = H * W
        L = ctx.shape[1]
        q = split_heads(q, N)    # (B, heads, N, head_dim)
        k = split_heads(k, L)    # (B, heads, L, head_dim)
        v = split_heads(v, L)    # (B, heads, L, head_dim)

        attn = torch.einsum("bhnd,bhld->bhnl", q * self.scale, k)  # (B, heads, N, L)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bhnl,bhld->bhnd", attn, v)              # (B, heads, N, d)
        out = out.transpose(1, 2).contiguous().view(B, N, self.inner_dim)
        out = self.proj_out(out)                                      # (B, N, C)
        out = out.view(B, H, W, C).permute(0, 3, 1, 2)              # (B, C, H, W)

        return residual + out

    def __repr__(self) -> str:
        return (
            f"CrossAttentionBlock("
            f"q={self.query_dim}, "
            f"ctx={self.context_dim}, "
            f"heads={self.num_heads})"
        )
