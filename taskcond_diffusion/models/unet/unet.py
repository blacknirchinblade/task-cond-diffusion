"""
taskcond_diffusion.models.unet.unet
=====================================
Task-conditioned UNet for image-to-image diffusion restoration.

Follows the Palette / ADM (DDPM++) encoder-decoder design with:

- Channel-concatenation image conditioning  — degraded image is
  concatenated to the noisy target along the channel axis (6-channel input).
- Sinusoidal time embedding + optional task-ID embedding, combined via
  addition and injected into every ResBlock via AdaGN (scale+shift).
- Self-attention blocks at configurable spatial resolutions.
- Optional cross-attention for text-prompt conditioning (Phase 5).
- Gradient checkpointing for VRAM-efficient training.

References
----------
- Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826
- ADM / Guided Diffusion (Dhariwal & Nichol, NeurIPS 2021). arXiv:2105.05233
- Improved DDPM (Nichol & Dhariwal, ICML 2021). arXiv:2102.09672

Public API::

    from taskcond_diffusion.models.unet import TaskCondUNet

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.load("configs/base/model.yaml").model
>>> model = TaskCondUNet(cfg)
>>> x     = torch.randn(2, 6, 64, 64)    # degraded (3) + noisy (3)
>>> t     = torch.randint(1, 1000, (2,))
>>> pred  = model(x, t)
>>> pred.shape
torch.Size([2, 3, 64, 64])
"""

from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from taskcond_diffusion.models.unet.attention import (
    CrossAttentionBlock,
    SelfAttentionBlock,
)
from taskcond_diffusion.models.unet.blocks import Downsample, ResBlock, Upsample
from taskcond_diffusion.models.unet.embeddings import (
    SinusoidalTimeEmbedding,
    TimeEmbeddingMLP,
)


def _norm(channels: int) -> nn.GroupNorm:
    """GroupNorm with the largest valid group count ≤ 32 for *channels*."""
    for ng in range(min(32, channels), 0, -1):
        if channels % ng == 0:
            return nn.GroupNorm(num_groups=ng, num_channels=channels, eps=1e-6)
    return nn.GroupNorm(num_groups=1, num_channels=channels, eps=1e-6)


class TaskCondUNet(nn.Module):
    """Task-conditioned U-Net diffusion backbone for universal restoration.

    Takes the concatenation of the degraded image and the noisy restoration
    target as input, together with the diffusion timestep and an optional
    task identifier, and predicts the noise (or x_0, depending on the
    diffusion model configuration).

    Parameters
    ----------
    cfg : DictConfig
        Model config node (``configs/base/model.yaml``).  Read fields:

        - ``in_channels``          : int  (default 6)
        - ``out_channels``         : int  (default 3)
        - ``base_channels``        : int  (default 128)
        - ``channel_multipliers``  : list[int] (default [1,2,4,8])
        - ``num_res_blocks``       : int  (default 2)
        - ``attention_resolutions``: list[int] (default [32,16])
        - ``dropout``              : float (default 0.1)
        - ``use_scale_shift_norm`` : bool (default True)
        - ``use_checkpoint``       : bool (default False)
        - ``time_embed_dim``       : int  (default 512)
        - ``conditioning.num_tasks``      : int (default 4)
        - ``conditioning.task_embed_dim`` : int (default 128)
        - ``conditioning.mode``   : str  (default "task_embed")
        - ``conditioning.context_dim``    : int (default 512, for cross-attn)

    Example
    -------
    >>> model = TaskCondUNet(OmegaConf.load("configs/base/model.yaml").model)
    >>> x    = torch.randn(2, 6, 64, 64)
    >>> t    = torch.randint(1, 1000, (2,))
    >>> pred = model(x, t, task_id=torch.tensor([0, 2]))
    >>> pred.shape
    torch.Size([2, 3, 64, 64])
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # ── Architecture hyper-parameters ────────────────────────────────────
        in_ch: int = int(cfg.get("in_channels", 6))
        out_ch: int = int(cfg.get("out_channels", 3))
        base: int = int(cfg.get("base_channels", 128))
        mults: list[int] = list(cfg.get("channel_multipliers", [1, 2, 4, 8]))
        n_res: int = int(cfg.get("num_res_blocks", 2))
        attn_res: set[int] = set(
            int(r) for r in cfg.get("attention_resolutions", [32, 16])
        )
        dropout: float = float(cfg.get("dropout", 0.1))
        use_ssn: bool = bool(cfg.get("use_scale_shift_norm", True))
        use_ckpt: bool = bool(cfg.get("use_checkpoint", False))
        self.image_size: int = int(cfg.get("image_size", 256))

        # ── Time embedding ────────────────────────────────────────────────────
        time_embed_dim: int = int(cfg.get("time_embed_dim", 512))
        self.time_emb = SinusoidalTimeEmbedding(base)
        self.time_mlp = TimeEmbeddingMLP(base, time_embed_dim)

        # ── Task / text conditioning ──────────────────────────────────────────
        cond_cfg: DictConfig = cfg.get("conditioning", {})
        self.cond_mode: str = str(cond_cfg.get("mode", "task_embed"))
        num_tasks: int = int(cond_cfg.get("num_tasks", 4))
        task_embed_dim: int = int(cond_cfg.get("task_embed_dim", 128))
        self.context_dim: int = int(cond_cfg.get("text_embed_dim", 512))

        self.task_embed: nn.Embedding | None = None
        self.task_proj: nn.Linear | None = None
        if "task_embed" in self.cond_mode or self.cond_mode == "both":
            self.task_embed = nn.Embedding(num_tasks, task_embed_dim)
            self.task_proj = nn.Linear(task_embed_dim, time_embed_dim)

        # The combined conditioning vector dimension passed into each ResBlock
        cond_embed_dim = time_embed_dim

        # ── Initial convolution ───────────────────────────────────────────────
        self.conv_in = nn.Conv2d(in_ch, base, kernel_size=3, padding=1)

        # ── Encoder ──────────────────────────────────────────────────────────
        current_res = self.image_size
        ch = base
        self.encoder: nn.ModuleList = nn.ModuleList()
        self.downsamplers: nn.ModuleList = nn.ModuleList()
        encoder_channels: list[int] = [ch]  # to track skip dims

        for level, mult in enumerate(mults):
            out = base * mult
            # Each level is a list of *slots*: [[ResBlock, optional Attn], ...]
            # One slot per n_res iteration; one skip stored per slot.
            level_slots: list[nn.ModuleList] = []

            for _ in range(n_res):
                slot: list[nn.Module] = [
                    ResBlock(ch, out, cond_embed_dim, dropout, use_ssn, use_ckpt)
                ]
                if current_res in attn_res:
                    slot.append(SelfAttentionBlock(out, num_heads=max(1, out // 64)))
                level_slots.append(nn.ModuleList(slot))
                ch = out
                encoder_channels.append(ch)

            self.encoder.append(nn.ModuleList(level_slots))

            # Downsample for all levels except the last
            if level < len(mults) - 1:
                self.downsamplers.append(Downsample(ch))
                current_res //= 2
            else:
                self.downsamplers.append(nn.Identity())

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.mid_res1 = ResBlock(ch, ch, cond_embed_dim, dropout, use_ssn, use_ckpt)
        self.mid_attn = SelfAttentionBlock(ch, num_heads=max(1, ch // 64))
        self.mid_res2 = ResBlock(ch, ch, cond_embed_dim, dropout, use_ssn, use_ckpt)

        # ── Decoder ──────────────────────────────────────────────────────────
        self.decoder: nn.ModuleList = nn.ModuleList()
        self.upsamplers: nn.ModuleList = nn.ModuleList()

        for level, mult in list(enumerate(mults))[::-1]:
            out = base * mult

            # Upsample before decoder blocks (except at the deepest level)
            if level < len(mults) - 1:
                current_res *= 2
                self.upsamplers.append(Upsample(ch))
            else:
                self.upsamplers.append(nn.Identity())

            level_slots = []
            for res_idx in range(n_res):
                skip_ch = encoder_channels.pop()
                in_ch_dec = ch + skip_ch
                slot = [
                    ResBlock(in_ch_dec, out, cond_embed_dim, dropout, use_ssn, use_ckpt)
                ]
                if current_res in attn_res:
                    slot.append(SelfAttentionBlock(out, num_heads=max(1, out // 64)))
                level_slots.append(nn.ModuleList(slot))
                ch = out

            self.decoder.append(nn.ModuleList(level_slots))

        # ── Output projection ─────────────────────────────────────────────────
        self.conv_out = nn.Sequential(
            _norm(ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_ch, kernel_size=3, padding=1),
        )

        # Zero-init output conv (follows Palette)
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict noise (or x_start, depending on diffusion config).

        Parameters
        ----------
        x : torch.Tensor
            Concatenated ``[condition, x_t]`` of shape ``(B, in_channels, H, W)``.
            For 3-channel images: in_channels = 6 (degraded + noisy).
        t : torch.Tensor
            Diffusion timestep indices, shape ``(B,)``, integer.
        task_id : torch.Tensor | None
            Task identifier per sample, shape ``(B,)``, values in
            ``{0, 1, 2, 3}``.  Required when ``conditioning.mode != "text_prompt"``.
        text_embed : torch.Tensor | None
            Pre-computed text embedding, shape ``(B, L, context_dim)``
            (from CLIP or InstructIR).  Required when
            ``conditioning.mode == "text_prompt"`` or ``"both"``.

        Returns
        -------
        torch.Tensor
            Predicted output, shape ``(B, out_channels, H, W)``.
        """
        # ── Conditioning vector ────────────────────────────────────────────
        cond_embed = self.time_mlp(self.time_emb(t))   # (B, time_embed_dim)

        if self.task_embed is not None and task_id is not None:
            t_emb = self.task_proj(self.task_embed(task_id))  # (B, time_embed_dim)
            cond_embed = cond_embed + t_emb

        # ── Encoder ───────────────────────────────────────────────────────
        h = self.conv_in(x)     # (B, base_ch, H, W)
        skips: list[torch.Tensor] = [h]

        for level_slots, downsampler in zip(self.encoder, self.downsamplers):
            for slot in level_slots:
                # Each slot = [ResBlock, optional Attention]
                for blk in slot:
                    if isinstance(blk, ResBlock):
                        h = blk(h, cond_embed)
                    elif isinstance(blk, SelfAttentionBlock):
                        h = blk(h)
                    elif isinstance(blk, CrossAttentionBlock):
                        h = blk(h, context=text_embed)
                skips.append(h)   # ONE skip per slot (after ResBlock + optional Attn)
            h = downsampler(h)

        # ── Bottleneck ─────────────────────────────────────────────────────
        h = self.mid_res1(h, cond_embed)
        h = self.mid_attn(h)
        h = self.mid_res2(h, cond_embed)

        # ── Decoder ────────────────────────────────────────────────────────
        for level_slots, upsampler in zip(self.decoder, self.upsamplers):
            h = upsampler(h)
            for slot in level_slots:
                s = skips.pop()   # pop skip corresponding to this slot
                for blk in slot:
                    if isinstance(blk, ResBlock):
                        h = torch.cat([h, s], dim=1)
                        h = blk(h, cond_embed)
                    elif isinstance(blk, SelfAttentionBlock):
                        h = blk(h)
                    elif isinstance(blk, CrossAttentionBlock):
                        h = blk(h, context=text_embed)

        return self.conv_out(h)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def count_parameters(self) -> int:
        """Count trainable parameters.

        Returns
        -------
        int
            Number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        params = self.count_parameters()
        return (
            f"TaskCondUNet("
            f"in={self.cfg.get('in_channels', 6)}, "
            f"out={self.cfg.get('out_channels', 3)}, "
            f"base={self.cfg.get('base_channels', 128)}, "
            f"mults={list(self.cfg.get('channel_multipliers', [1,2,4,8]))}, "
            f"params={params:,})"
        )
