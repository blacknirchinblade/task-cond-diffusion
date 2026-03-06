"""
taskcond_diffusion.models.conditioning.prompt_encoder
=======================================================
CLIP-based text prompt encoder for language-guided image restoration.

Wraps a frozen CLIP text encoder (``openai/clip-vit-base-patch32``).
Text prompts are encoded to dense sequence embeddings used for
cross-attention conditioning in the UNet decoder (Extension 4).

This module implements the *text-prompt conditioning* described in:

- InstructIR (Conde et al., arXiv:2401.16468 2024): natural-language
  instruction-based image restoration.
- DA-CLIP (Luo et al., ICLR 2024): degradation-aware CLIP conditioning.
  arXiv:2308.01571

Typical prompts per task::

    "denoise":  "a noisy image degraded by Gaussian noise"
    "deblur":   "a blurry image with motion blur artifacts"
    "superres": "a low-resolution image lacking fine details"
    "lowlight": "a dark underexposed low-light photograph"

References
----------
- CLIP (Radford et al., ICML 2021): text-image contrastive pretraining.
  arXiv:2103.00020
- DA-CLIP (Luo et al., ICLR 2024). arXiv:2308.01571
- InstructIR (Conde et al., 2024). arXiv:2401.16468

Public API::

    from taskcond_diffusion.models.conditioning.prompt_encoder import (
        TextPromptEncoder,
        TASK_DEFAULT_PROMPTS,
    )

Example
-------
>>> encoder = TextPromptEncoder()
>>> embeds = encoder(["denoise", "lowlight"])
>>> embeds.shape    # (2, 77, 512)  — 77 CLIP tokens, 512-dim
"""

from __future__ import annotations

import torch
import torch.nn as nn

# Default natural-language prompts for each task (used when no custom
# prompt is provided).  These follow the InstructIR / DA-CLIP convention.
TASK_DEFAULT_PROMPTS: dict[str, str] = {
    "denoise":  "restore a noisy image by removing Gaussian noise",
    "deblur":   "deblur a motion-blurred image to recover sharp details",
    "superres": "super-resolve a low-resolution image to high resolution",
    "lowlight": "enhance a dark low-light image to normal exposure",
}


class TextPromptEncoder(nn.Module):
    """Frozen CLIP text encoder for language-guided restoration conditioning.

    Encodes text prompts (strings) to per-token embedding sequences.
    The CLIP backbone is kept **frozen** — only the optional projection
    head is trainable.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier (default ``"openai/clip-vit-base-patch32"``).
    out_dim : int | None
        If not ``None``, a learned linear projection maps the CLIP
        output to this dimension.  If ``None``, returns raw CLIP dim
        (512 for ViT-B/32).
    freeze : bool
        If True (default), freeze all CLIP parameters.

    Notes
    -----
    - Requires `transformers` package.
    - On first use, downloads CLIP weights from HuggingFace (~600MB).
    - The encoder returns **full token sequences**, not just the
      pooled [CLS] token, so cross-attention layers can attend to
      individual word positions.

    Example
    -------
    >>> enc = TextPromptEncoder()
    >>> out = enc(["denoise the image", "enhance dark image"])
    >>> out.shape   # (B, 77, 512)
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        out_dim: int | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.freeze = freeze

        # Lazy import to avoid hard dependency when not using text conditioning
        try:
            from transformers import CLIPTextModel, CLIPTokenizer  # type: ignore
        except ImportError as e:
            raise ImportError(
                "TextPromptEncoder requires 'transformers'. "
                "Install with: pip install transformers"
            ) from e

        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)
        self.clip = CLIPTextModel.from_pretrained(model_name)

        if freeze:
            for param in self.clip.parameters():
                param.requires_grad_(False)

        # CLIP hidden size (512 for ViT-B/32)
        self.clip_dim: int = self.clip.config.hidden_size

        # Optional learnable projection
        self.proj: nn.Linear | None = None
        if out_dim is not None and out_dim != self.clip_dim:
            self.proj = nn.Linear(self.clip_dim, out_dim)

        self.effective_dim: int = out_dim if out_dim is not None else self.clip_dim

    def forward(
        self,
        prompts: list[str] | str,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Encode text prompts to embedding sequences.

        Parameters
        ----------
        prompts : list[str] | str
            Text prompts, one per sample.  Task names (e.g. "denoise")
            are automatically expanded to their default prompt.
        device : torch.device | str | None
            Target device for output tensor.  Inferred from CLIP weights
            if ``None``.

        Returns
        -------
        torch.Tensor
            Token embeddings, shape ``(B, L, clip_dim)`` where
            ``L ≤ 77`` (CLIP max token length).
        """
        if isinstance(prompts, str):
            prompts = [prompts]

        # Expand task-name shortcuts
        prompts = [
            TASK_DEFAULT_PROMPTS.get(p, p) for p in prompts
        ]

        if device is None:
            device = next(self.clip.parameters()).device

        tokens = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True,
        ).to(device)

        with torch.set_grad_enabled(not self.freeze):
            outputs = self.clip(**tokens)

        embeds = outputs.last_hidden_state    # (B, L, clip_dim)

        if self.proj is not None:
            embeds = self.proj(embeds)

        return embeds

    def __repr__(self) -> str:
        return (
            f"TextPromptEncoder("
            f"model='{self.model_name}', "
            f"dim={self.effective_dim}, "
            f"frozen={self.freeze})"
        )
