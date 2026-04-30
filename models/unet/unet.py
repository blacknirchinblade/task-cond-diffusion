from __future__ import annotations

from typing import Optional

import torch
from torch.utils.checkpoint import checkpoint
from omegaconf import DictConfig
from torch import Tensor, nn

from models.unet.blocks import (
    AttentionBlock,
    Downsample,
    ResBlock,
    Upsample,
)
from models.unet.embeddings import TimestepMLP


class ConditionalUNet(nn.Module):
    """Conditional UNet for image-to-image diffusion following the Palette architecture.

    Implements the UNet from *Palette: Image-to-Image Diffusion Models*
    (Saharia et al., SIGGRAPH 2022) with Adaptive Group Normalization
    (AdaGN) conditioning from *Diffusion Models Beat GANs on Image
    Synthesis* (Dhariwal & Nichol, 2021).

    The network predicts the noise component given a noisy image, a
    conditioning (degraded) image, and a diffusion timestep.  The noisy
    image and condition are concatenated along the channel axis before
    being fed into the network.

    Supports gradient checkpointing for memory-efficient training of large models.

    Args:
        config: An OmegaConf ``DictConfig`` whose ``model`` key contains the
            architecture hyper-parameters (see ``configs/base/model.yaml``).
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        cfg = config.model

        self.in_channels: int = cfg.in_channels
        self.out_channels: int = cfg.out_channels
        base_ch: int = cfg.base_channels
        ch_mults: list[int] = list(cfg.channel_multipliers)
        num_res_blocks: int = cfg.num_res_blocks
        attn_resolutions: list[int] = list(cfg.attention_resolutions)
        dropout: float = cfg.dropout
        num_heads: int = cfg.num_heads
        use_ssn: bool = cfg.use_scale_shift_norm
        use_flash_attn: bool = bool(cfg.get("use_flash_attention", True))
        time_embed_dim: int = cfg.time_embed_dim

        self.num_levels = len(ch_mults)
        self.num_res_blocks = num_res_blocks
        self.time_embed_dim = time_embed_dim

        # Gradient checkpointing flag (disabled by default, enable for training)
        self.use_gradient_checkpointing: bool = False

        # --- Time embedding ---
        self.time_embed = TimestepMLP(time_embed_dim, time_embed_dim)

        # --- Input convolution ---
        self.input_conv = nn.Conv2d(
            self.in_channels, base_ch, kernel_size=3, padding=1,
        )

        # ------------------------------------------------------------------ #
        #  Encoder                                                            #
        # ------------------------------------------------------------------ #
        self.encoder_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        # Track the channel dimension at every point where we store a skip
        # connection so the decoder can match them exactly.
        skip_channels: list[int] = [base_ch]
        ch_in = base_ch
        current_res = 1  # relative resolution (1 = full)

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
                current_res *= 2  # resolution halved

        # ------------------------------------------------------------------ #
        #  Middle (bottleneck)                                                #
        # ------------------------------------------------------------------ #
        self.mid_block1 = ResBlock(ch_in, ch_in, time_embed_dim, dropout, use_ssn)
        self.mid_attn = AttentionBlock(ch_in, num_heads, use_flash_attn=use_flash_attn)
        self.mid_block2 = ResBlock(ch_in, ch_in, time_embed_dim, dropout, use_ssn)

        # Expose for confidence head / external consumers.
        self.bottleneck_channels = ch_in

        # ------------------------------------------------------------------ #
        #  Decoder                                                            #
        # ------------------------------------------------------------------ #
        # Following the OpenAI guided-diffusion architecture:
        # For each level (from deepest to shallowest):
        #   - num_res_blocks + 1 ResBlocks, each consuming one skip
        #   - The extra +1 accounts for the downsample skip at that resolution
        #   - Upsample happens AFTER all blocks at a level (except the last)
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

    # -- Helpers exposed for sub-classes ----------------------------------- #

    def enable_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing for memory-efficient training.

        When enabled, activations are not stored during forward pass and
        are recomputed during backward pass, trading compute for memory.
        This can reduce memory usage by ~30-50% at the cost of ~20-30%
        slower training.
        """
        self.use_gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        """Disable gradient checkpointing (default mode)."""
        self.use_gradient_checkpointing = False

    def _compute_time_embedding(
        self,
        t: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute the time conditioning vector.

        Sub-classes (e.g. ``TaskConditionedUNet``) override this to inject
        additional conditioning signals.

        Args:
            t: Timestep tensor of shape ``(B,)``.
            task_id: Optional task identifier tensor of shape ``(B,)``.

        Returns:
            Conditioning vector of shape ``(B, time_embed_dim)``.
        """
        return self.time_embed(t)

    def _checkpoint_block(
        self,
        block: nn.Module,
        x: Tensor,
        emb: Tensor,
    ) -> Tensor:
        """Apply a block with optional gradient checkpointing.

        Args:
            block: ResBlock or similar module.
            x: Input feature map.
            emb: Conditioning embedding.

        Returns:
            Output feature map.
        """
        if self.use_gradient_checkpointing and self.training:
            return checkpoint(block, x, emb, use_reentrant=False)
        return block(x, emb)

    def _encode(
        self,
        x: Tensor,
        emb: Tensor,
    ) -> tuple[Tensor, list[Tensor]]:
        """Run the encoder and collect skip-connection tensors.

        Args:
            x: Feature map after the input convolution.
            emb: Time/task conditioning vector.

        Returns:
            Tuple of (encoded features, list of skip-connection tensors).
        """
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

    def _middle(self, x: Tensor, emb: Tensor) -> Tensor:
        """Run the bottleneck (middle) blocks with optional gradient checkpointing.

        Args:
            x: Encoded feature map.
            emb: Time/task conditioning vector.

        Returns:
            Feature map after the middle blocks.
        """
        x = self._checkpoint_block(self.mid_block1, x, emb)
        x = self.mid_attn(x)
        x = self._checkpoint_block(self.mid_block2, x, emb)
        return x

    def _decode(
        self,
        x: Tensor,
        emb: Tensor,
        skips: list[Tensor],
    ) -> Tensor:
        """Run the decoder with optional gradient checkpointing.

        Args:
            x: Feature map from the middle block.
            emb: Time/task conditioning vector.
            skips: List of skip-connection tensors (modified in-place via pop).

        Returns:
            Decoded feature map.
        """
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

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        condition: Tensor,
        task_id: Optional[Tensor] = None,
    ) -> Tensor:
        """Predict the noise component for the given noisy input.

        Args:
            x: Noisy image of shape ``(B, 3, H, W)``.
            t: Diffusion timestep of shape ``(B,)``.
            condition: Degraded input image of shape ``(B, 3, H, W)``.
            task_id: Optional task identifier of shape ``(B,)`` (integer).

        Returns:
            Predicted noise of shape ``(B, 3, H, W)``.
        """
        x = torch.cat([x, condition], dim=1)
        x = self.input_conv(x)

        emb = self._compute_time_embedding(t, task_id)

        x, skips = self._encode(x, emb)
        x = self._middle(x, emb)
        x = self._decode(x, emb, skips)

        return self.out_conv(self.out_act(self.out_norm(x)))
