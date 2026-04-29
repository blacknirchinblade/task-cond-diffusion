"""Learned prompt encoder for task-prompt conditioning.

Extension 4: Replaces simple task embeddings with learnable prompt tokens
per task, encoded via an MLP and injected via cross-attention into the UNet.

Reference:
    - PromptIR (Potlapalli et al., NeurIPS 2023) for prompt-based restoration
    - Palette limitation: no task-aware conditioning mechanism
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class PromptEncoder(nn.Module):
    """Learnable prompt token encoder for task conditioning via cross-attention.

    Maintains a bank of learnable prompt tokens for each task. Given a task ID,
    retrieves and projects the corresponding tokens to serve as Key/Value
    inputs for cross-attention in the UNet.

    Args:
        num_tasks: Number of distinct restoration tasks.
        num_prompt_tokens: Number of learnable tokens per task.
        prompt_embed_dim: Dimensionality of each prompt token.
        output_dim: Output dimension after projection (must match UNet channels
            at the cross-attention layer).
    """

    def __init__(
        self,
        num_tasks: int,
        num_prompt_tokens: int,
        prompt_embed_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.prompt_tokens = nn.Parameter(
            torch.randn(num_tasks, num_prompt_tokens, prompt_embed_dim) * 0.02
        )
        self.projection = nn.Sequential(
            nn.Linear(prompt_embed_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )
        self.num_prompt_tokens = num_prompt_tokens

    def forward(self, task_id: Tensor) -> Tensor:
        """Retrieve and project prompt tokens for the given task.

        Args:
            task_id: Integer task identifier tensor of shape ``(B,)``.

        Returns:
            Projected prompt embeddings of shape
            ``(B, num_prompt_tokens, output_dim)``.
        """
        tokens = self.prompt_tokens[task_id]
        return self.projection(tokens)
