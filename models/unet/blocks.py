from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    use_flash_attn: bool,
) -> Tensor:
    """Compute SDPA with flash/effective/math fallback across torch versions."""
    attn_mod = getattr(torch.nn, "attention", None)
    if attn_mod is not None and hasattr(attn_mod, "sdpa_kernel") and hasattr(attn_mod, "SDPBackend"):
        sdp_backend = attn_mod.SDPBackend
        backends = [sdp_backend.MATH]

        if hasattr(sdp_backend, "EFFICIENT_ATTENTION"):
            backends.insert(0, sdp_backend.EFFICIENT_ATTENTION)
        if use_flash_attn and hasattr(sdp_backend, "FLASH_ATTENTION"):
            backends.insert(0, sdp_backend.FLASH_ATTENTION)

        with attn_mod.sdpa_kernel(backends):
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)


class ResBlock(nn.Module):
    """Residual block with optional Adaptive Group Normalization (AdaGN).

    Architecture::

        GroupNorm -> SiLU -> Conv3x3 -> GroupNorm -> SiLU -> Dropout -> Conv3x3
                                                   ^
                                                   | (scale-shift from cond_embed)
        + skip connection (1x1 conv if channel dims differ)

    When ``use_scale_shift_norm`` is ``True`` the conditioning embedding is
    projected to ``2 * out_channels`` and split into *scale* and *shift*
    tensors.  These are applied after the second GroupNorm as::

        h = GroupNorm(h) * (1 + scale) + shift

    This Adaptive Group Normalization scheme is introduced in *Diffusion
    Models Beat GANs on Image Synthesis* (Dhariwal & Nichol, 2021).

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        cond_embed_dim: Dimensionality of the conditioning vector (e.g.
            time embedding dimension).
        dropout: Dropout probability.
        use_scale_shift_norm: If ``True``, apply AdaGN conditioning.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_embed_dim: int,
        dropout: float = 0.0,
        use_scale_shift_norm: bool = True,
    ) -> None:
        super().__init__()
        self.use_scale_shift_norm = use_scale_shift_norm

        # Ensure num_groups divides channels evenly
        num_groups_1 = min(32, in_channels)
        while in_channels % num_groups_1 != 0:
            num_groups_1 -= 1
        self.norm1 = nn.GroupNorm(num_groups=num_groups_1, num_channels=in_channels)

        num_groups_2 = min(32, out_channels)
        while out_channels % num_groups_2 != 0:
            num_groups_2 -= 1
        self.norm2 = nn.GroupNorm(num_groups=num_groups_2, num_channels=out_channels)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

        cond_proj_dim = 2 * out_channels if use_scale_shift_norm else out_channels
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_embed_dim, cond_proj_dim),
        )

        self.skip_connection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor, cond_embed: Tensor) -> Tensor:
        """Apply the residual block.

        Args:
            x: Input feature map of shape ``(B, C_in, H, W)``.
            cond_embed: Conditioning vector of shape ``(B, cond_embed_dim)``.

        Returns:
            Output feature map of shape ``(B, C_out, H, W)``.
        """
        h = self.act(self.norm1(x))
        h = self.conv1(h)

        cond = self.cond_proj(cond_embed)[:, :, None, None]

        if self.use_scale_shift_norm:
            scale, shift = cond.chunk(2, dim=1)
            h = self.norm2(h) * (1.0 + scale) + shift
            h = self.act(h)
        else:
            h = h + cond
            h = self.act(self.norm2(h))

        h = self.dropout(h)
        h = self.conv2(h)
        return h + self.skip_connection(x)


class AttentionBlock(nn.Module):
    """Multi-head self-attention block for spatial feature maps.

    Applies GroupNorm, reshapes the spatial tensor to a sequence, performs
    scaled dot-product multi-head attention with flash attention when available,
    and reshapes back.

    Args:
        channels: Number of input (and output) channels.
        num_heads: Number of attention heads.
        use_flash_attn: Whether to enable flash attention (PyTorch 2.0+).
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        use_flash_attn: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.use_flash_attn = use_flash_attn

        # Ensure num_groups divides channels evenly
        num_groups = min(32, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, kernel_size=1)
        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Apply multi-head self-attention with optional flash attention.

        Args:
            x: Input feature map of shape ``(B, C, H, W)``.

        Returns:
            Output feature map of shape ``(B, C, H, W)``.
        """
        b, c, h, w = x.shape
        residual = x

        x = self.norm(x).view(b, c, h * w)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        k = k.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        v = v.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)

        attn = _scaled_dot_product_attention(q, k, v, self.use_flash_attn)

        attn = attn.transpose(2, 3).contiguous().view(b, c, h * w)
        out = self.proj_out(attn).view(b, c, h, w)
        return out + residual


class Downsample(nn.Module):
    """Spatial 2x downsampling via strided convolution.

    Args:
        channels: Number of input (and output) channels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Downsample the spatial dimensions by a factor of 2.

        Args:
            x: Input feature map of shape ``(B, C, H, W)``.

        Returns:
            Downsampled feature map of shape ``(B, C, H/2, W/2)``.
        """
        return self.conv(x)


class Upsample(nn.Module):
    """Spatial 2x upsampling via nearest-neighbor interpolation followed by convolution.

    Args:
        channels: Number of input (and output) channels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Upsample the spatial dimensions by a factor of 2.

        Args:
            x: Input feature map of shape ``(B, C, H, W)``.

        Returns:
            Upsampled feature map of shape ``(B, C, 2H, 2W)``.
        """
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class CrossAttentionBlock(nn.Module):
    """Cross-attention block for prompt conditioning.

    Query is derived from spatial features while Key and Value come from
    external prompt embeddings.  Used when prompt conditioning (Extension 4)
    is enabled. Supports flash attention for improved performance.

    Args:
        channels: Number of spatial feature channels (query dimension).
        context_dim: Dimensionality of the prompt embeddings (key/value).
        num_heads: Number of attention heads.
        use_flash_attn: Whether to enable flash attention (PyTorch 2.0+).
    """

    def __init__(
        self,
        channels: int,
        context_dim: int,
        num_heads: int = 4,
        use_flash_attn: bool = True,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.use_flash_attn = use_flash_attn

        # Ensure num_groups divides channels evenly
        num_groups = min(32, channels)
        while channels % num_groups != 0:
            num_groups -= 1
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.q_proj = nn.Conv1d(channels, channels, kernel_size=1)
        self.k_proj = nn.Linear(context_dim, channels)
        self.v_proj = nn.Linear(context_dim, channels)
        self.proj_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: Tensor, context: Tensor) -> Tensor:
        """Apply cross-attention between spatial features and prompt embeddings.

        Args:
            x: Spatial feature map of shape ``(B, C, H, W)``.
            context: Prompt embeddings of shape ``(B, num_tokens, context_dim)``.

        Returns:
            Output feature map of shape ``(B, C, H, W)``.
        """
        b, c, h, w = x.shape
        residual = x

        x_flat = self.norm(x).view(b, c, h * w)
        q = self.q_proj(x_flat)

        k = self.k_proj(context).transpose(1, 2)
        v = self.v_proj(context).transpose(1, 2)

        q = q.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        k = k.view(b, self.num_heads, self.head_dim, -1).transpose(2, 3)
        v = v.view(b, self.num_heads, self.head_dim, -1).transpose(2, 3)

        attn = _scaled_dot_product_attention(q, k, v, self.use_flash_attn)

        attn = attn.transpose(2, 3).contiguous().view(b, c, h * w)
        out = self.proj_out(attn).view(b, c, h, w)
        return out + residual
