"""
taskcond_diffusion.models.conditioning.task_embedding
=======================================================
Learnable task-ID embedding that maps a discrete task identifier to a
continuous vector used to condition the UNet diffusion backbone.

The task embedding is added to the time embedding before injection into
every ResBlock via AdaGN (scale+shift), following the multi-task
conditioning design of PromptIR and Palette.

Task ID convention (must match ``data/degradations/pipeline.py``)::

    0 → denoise
    1 → deblur
    2 → superres
    3 → lowlight

References
----------
- PromptIR (Potlapalli et al., NeurIPS 2023): prompt-based image
  restoration with learned degradation prompts. arXiv:2306.13090
- Palette (Saharia et al., SIGGRAPH 2022): conditioning architecture.
  arXiv:2111.05826

Public API::

    from taskcond_diffusion.models.conditioning.task_embedding import TaskEmbedding

Example
-------
>>> emb = TaskEmbedding(num_tasks=4, embed_dim=128, out_dim=512)
>>> task_ids = torch.tensor([0, 2, 1])
>>> out = emb(task_ids)
>>> out.shape
torch.Size([3, 512])
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TaskEmbedding(nn.Module):
    """Learnable embedding for discrete task IDs.

    Maps each task ID to a dense vector, then projects it to the
    time-embedding dimension so it can be directly added to the time
    embedding.

    Parameters
    ----------
    num_tasks : int
        Number of distinct restoration tasks (default 4).
    embed_dim : int
        Internal embedding dimensionality (default 128).
    out_dim : int
        Output dimension; should match ``time_embed_dim`` of the UNet
        so that task and time embeddings can be summed (default 512).
    dropout : float
        Dropout on the projected output (default 0.0).

    Example
    -------
    >>> te = TaskEmbedding(num_tasks=4, embed_dim=128, out_dim=512)
    >>> ids = torch.tensor([0, 1, 2, 3])
    >>> te(ids).shape
    torch.Size([4, 512])
    """

    def __init__(
        self,
        num_tasks: int = 4,
        embed_dim: int = 128,
        out_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_tasks = num_tasks
        self.embed_dim = embed_dim
        self.out_dim = out_dim

        self.embed = nn.Embedding(num_tasks, embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, task_id: torch.Tensor) -> torch.Tensor:
        """Compute task conditioning vector.

        Parameters
        ----------
        task_id : torch.Tensor
            Integer task indices, shape ``(B,)``.  Values in
            ``{0, …, num_tasks-1}``.

        Returns
        -------
        torch.Tensor
            Task embedding, shape ``(B, out_dim)``.
        """
        return self.proj(self.embed(task_id))

    def __repr__(self) -> str:
        return (
            f"TaskEmbedding("
            f"num_tasks={self.num_tasks}, "
            f"embed_dim={self.embed_dim}, "
            f"out_dim={self.out_dim})"
        )
