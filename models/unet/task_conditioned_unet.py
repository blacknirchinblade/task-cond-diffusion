"""Conditional UNet with extended conditioning: task embeddings, prompt cross-attention,
and confidence head output.

This is the fully-featured backbone that supports all four proposed extensions:
1. Task identity embedding (baseline extension)
2. Prompt-based conditioning via cross-attention (Extension 4)
3. Confidence head for adaptive early stopping (Extension 1)
4. Frequency-aware training (via combined loss, wired in trainer)
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.checkpoint import checkpoint
from omegaconf import DictConfig
from torch import Tensor, nn

from models.unet.blocks import (
    AttentionBlock,
    CrossAttentionBlock,
    Downsample,
    ResBlock,
    Upsample,
)
from models.unet.embeddings import TimestepMLP
from models.conditioning.task_embedding import TaskEmbedding
from models.conditioning.prompt_encoder import PromptEncoder
from models.conditioning.confidence_head import ConfidenceHead


class TaskConditionedUNet(nn.Module):
    """Fully-conditioned UNet for universal image restoration.

    Combines:
    - Time embedding (diffusion timestep)
    - Task embedding (learnable task identity)
    - Prompt conditioning (cross-attention at bottleneck, optional)
    - Confidence head (adaptive early stopping, optional)

    Args:
        config: OmegaConf DictConfig with model, task_conditioning,
            prompt_conditioning, and confidence_head sections.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        model_cfg = config.model

        self.in_channels: int = model_cfg.in_channels
        self.out_channels: int = model_cfg.out_channels
        base_ch: int = model_cfg.base_channels
        ch_mults: list[int] = list(model_cfg.channel_multipliers)
        num_res_blocks: int = model_cfg.num_res_blocks
        attn_resolutions: list[int] = list(model_cfg.attention_resolutions)
        dropout: float = model_cfg.dropout
        num_heads: int = model_cfg.num_heads
        use_ssn: bool = model_cfg.use_scale_shift_norm
        use_flash_attn: bool = bool(model_cfg.get("use_flash_attention", True))
        time_embed_dim: int = model_cfg.time_embed_dim

        self.num_levels = len(ch_mults)
        self.num_res_blocks = num_res_blocks
        self.time_embed_dim = time_embed_dim
        self.use_gradient_checkpointing: bool = False

        # --- Time embedding ---
        self.time_embed = TimestepMLP(time_embed_dim, time_embed_dim)

        # --- Task embedding ---
        task_cfg = model_cfg.get("task_conditioning", {})
        self.use_task_conditioning: bool = bool(task_cfg.get("enabled", False))
        if self.use_task_conditioning:
            self.task_embedding = TaskEmbedding(
                num_tasks=task_cfg.num_tasks,
                embed_dim=task_cfg.task_embed_dim,
                output_dim=time_embed_dim,
            )

        # --- Prompt conditioning (cross-attention at bottleneck) ---
        prompt_cfg = model_cfg.get("prompt_conditioning", {})
        self.use_prompt_conditioning: bool = bool(prompt_cfg.get("enabled", False))
        if self.use_prompt_conditioning:
            self.prompt_encoder = PromptEncoder(
                num_tasks=prompt_cfg.num_tasks,
                num_prompt_tokens=prompt_cfg.num_prompt_tokens,
                prompt_embed_dim=prompt_cfg.prompt_embed_dim,
                output_dim=time_embed_dim,
            )
            # Add cross-attention layer after the bottleneck
            self.bottleneck_cross_attn = CrossAttentionBlock(
                channels=base_ch * ch_mults[-1],
                context_dim=time_embed_dim,
                num_heads=num_heads,
                use_flash_attn=use_flash_attn,
            )

        # --- Confidence head (Extension 1: adaptive early stopping) ---
        conf_cfg = model_cfg.get("confidence_head", {})
        self.use_confidence_head: bool = bool(conf_cfg.get("enabled", False))
        if self.use_confidence_head:
            hidden_dim = conf_cfg.get("hidden_dim", 256)
            self.confidence_head = ConfidenceHead(
                in_channels=self.in_channels,
                hidden_dim=hidden_dim,
            )

        # --- Input convolution ---
        self.input_conv = nn.Conv2d(
            self.in_channels, base_ch, kernel_size=3, padding=1,
        )

        # ------------------------------------------------------------------ #
        #  Encoder                                                            #
        # ------------------------------------------------------------------ #
        self.encoder_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        skip_channels: list[int] = [base_ch]
        ch_in = base_ch
        current_res = 1

        for level, mult in enumerate(ch_mults):
            ch_out = base_ch * mult
            level_blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                layers: list[nn.Module] = [
                    ResBlock(ch_in, ch_out, time_embed_dim, dropout, use_ssn),
                ]
                if current_res in attn_resolutions:
                    layers.append(AttentionBlock(ch_out, num_heads, use_flash_attn=use_flash_attn))
                level_blocks.append(nn.ModuleList(layers))
                ch_in = ch_out
                skip_channels.append(ch_in)

            self.encoder_blocks.append(level_blocks)

            if level < self.num_levels - 1:
                self.downsamples.append(Downsample(ch_in))
                skip_channels.append(ch_in)
                current_res *= 2

        # ------------------------------------------------------------------ #
        #  Middle (bottleneck)                                                #
        # ------------------------------------------------------------------ #
        self.mid_block1 = ResBlock(ch_in, ch_in, time_embed_dim, dropout, use_ssn)
        self.mid_attn = AttentionBlock(ch_in, num_heads, use_flash_attn=use_flash_attn)
        self.mid_block2 = ResBlock(ch_in, ch_in, time_embed_dim, dropout, use_ssn)

        self.bottleneck_channels = ch_in

        # ------------------------------------------------------------------ #
        #  Decoder                                                            #
        # ------------------------------------------------------------------ #
        self.decoder_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        for level in reversed(range(self.num_levels)):
            ch_out = base_ch * ch_mults[level]
            level_blocks = nn.ModuleList()

            for i in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                layers: list[nn.Module] = [
                    ResBlock(
                        ch_in + skip_ch, ch_out, time_embed_dim, dropout, use_ssn,
                    ),
                ]
                res_for_level = 2 ** level
                if res_for_level in attn_resolutions:
                    layers.append(AttentionBlock(ch_out, num_heads, use_flash_attn=use_flash_attn))
                level_blocks.append(nn.ModuleList(layers))
                ch_in = ch_out

            self.decoder_blocks.append(level_blocks)

            if level > 0:
                self.upsamples.append(Upsample(ch_in))

        # ------------------------------------------------------------------ #
        #  Output                                                             #
        # ------------------------------------------------------------------ #
        self.out_norm = nn.GroupNorm(num_groups=32, num_channels=ch_in)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(ch_in, self.out_channels, kernel_size=3, padding=1)

    # ------------------------------------------------------------------ #
    #  Forward helpers                                                    #
    # ------------------------------------------------------------------ #

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing for memory-efficient training."""
        self.use_gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing."""
        self.use_gradient_checkpointing = False

    def _compute_conditioning(
        self,
        t: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Compute time embedding + task embedding + optional prompt.

        Args:
            t: Timestep tensor of shape ``(B,)``.
            task_id: Task identifier tensor of shape ``(B,)``.

        Returns:
            Tuple of (time+task embedding, prompt embedding or None).
        """
        time_emb = self.time_embed(t)

        if self.use_task_conditioning and task_id is not None:
            time_emb = time_emb + self.task_embedding(task_id)

        prompt_emb = None
        if self.use_prompt_conditioning and task_id is not None:
            prompt_emb = self.prompt_encoder(task_id)

        return time_emb, prompt_emb

    def _checkpoint_block(
        self,
        block: nn.Module,
        x: Tensor,
        emb: Tensor,
    ) -> Tensor:
        """Apply a block with optional gradient checkpointing."""
        if self.use_gradient_checkpointing and self.training:
            return checkpoint(block, x, emb, use_reentrant=False)
        return block(x, emb)

    def _encode(
        self,
        x: Tensor,
        emb: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run the encoder and collect skip-connection tensors."""
        skips: list[Tensor] = [x]

        for level, level_blocks in enumerate(self.encoder_blocks):
            for block_layers in level_blocks:
                x = self._checkpoint_block(block_layers[0], x, emb)
                if len(block_layers) > 1:
                    x = block_layers[1](x)
                skips.append(x)

            if level < self.num_levels - 1:
                x = self.downsamples[level](x)
                skips.append(x)

        return x, skips

    def _middle(
        self,
        x: Tensor,
        emb: Tensor,
        prompt_emb: Optional[Tensor] = None,
    ) -> Tensor:
        """Run bottleneck blocks with optional cross-attention."""
        x = self._checkpoint_block(self.mid_block1, x, emb)
        x = self.mid_attn(x)

        # Cross-attention with prompt tokens at bottleneck
        if self.use_prompt_conditioning and prompt_emb is not None:
            x = self.bottleneck_cross_attn(x, context=prompt_emb)

        x = self._checkpoint_block(self.mid_block2, x, emb)
        return x

    def _decode(
        self,
        x: Tensor,
        emb: Tensor,
        skips: list[Tensor],
    ) -> Tensor:
        """Run the decoder."""
        for level_idx, level_blocks in enumerate(self.decoder_blocks):
            for block_layers in level_blocks:
                skip = skips.pop()
                x = torch.cat([x, skip], dim=1)
                x = self._checkpoint_block(block_layers[0], x, emb)
                if len(block_layers) > 1:
                    x = block_layers[1](x)

            if level_idx < len(self.upsamples):
                x = self.upsamples[level_idx](x)

        return x

    # ------------------------------------------------------------------ #
    #  Public forward API                                                 #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        condition: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> dict:
        """Predict the noise component and optionally output confidence.

        Args:
            x: Noisy image of shape ``(B, 3, H, W)``.
            t: Diffusion timestep of shape ``(B,)``.
            condition: Degraded input image of shape ``(B, 3, H, W)``.
            task_id: Optional task identifier of shape ``(B,)``.

        Returns:
            Dictionary with keys:
            - ``"noise_pred"``: Predicted noise of shape ``(B, 3, H, W)``.
            - ``"confidence"``: Optional confidence score of shape ``(B, 1)``
              (only present if confidence head is enabled).
        """
        x_in = torch.cat([x, condition], dim=1)
        x_in = self.input_conv(x_in)

        emb, prompt_emb = self._compute_conditioning(t, task_id)

        x_enc, skips = self._encode(x_in, emb)
        x_mid = self._middle(x_enc, emb, prompt_emb)
        x_dec = self._decode(x_mid, emb, skips)

        noise_pred = self.out_conv(self.out_act(self.out_norm(x_dec)))

        result: dict = {"noise_pred": noise_pred}

        # Compute confidence from current estimate + condition
        if self.use_confidence_head and hasattr(self, "confidence_head"):
            # Use the decoder output as the "current sample" estimate
            confidence = self.confidence_head(x_dec, x_in)
            result["confidence"] = confidence

        return result

    def predict_noise(
        self,
        x: Tensor,
        t: Tensor,
        condition: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> Tensor:
        """Backward-compatible wrapper that returns just the noise prediction.

        This matches the signature expected by :class:`ReverseDiffusion`
        and other callers that only need the noise prediction.

        Args:
            x: Noisy image of shape ``(B, 3, H, W)``.
            t: Diffusion timestep of shape ``(B,)``.
            condition: Degraded input image of shape ``(B, 3, H, W)``.
            task_id: Optional task identifier of shape ``(B,)``.

        Returns:
            Predicted noise of shape ``(B, 3, H, W)``.
        """
        result = self.forward(x, t, condition, task_id=task_id)
        return result["noise_pred"]
