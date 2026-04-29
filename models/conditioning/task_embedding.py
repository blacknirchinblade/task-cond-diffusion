from __future__ import annotations

from torch import Tensor, nn


class TaskEmbedding(nn.Module):
    """Learnable task embedding with MLP projection.

    Maps a discrete task identifier to a continuous vector suitable for
    conditioning a diffusion model.

    Architecture::

        nn.Embedding -> Linear -> SiLU -> Linear

    Args:
        num_tasks: Total number of distinct restoration tasks.
        embed_dim: Dimensionality of the raw embedding table.
        output_dim: Dimensionality of the projected output vector.
    """

    def __init__(self, num_tasks: int, embed_dim: int, output_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_tasks, embed_dim)
        self.projection = nn.Sequential(
            nn.Linear(embed_dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim),
        )

    def forward(self, task_id: Tensor) -> Tensor:
        """Look up and project the task embedding.

        Args:
            task_id: Integer task identifier tensor of shape ``(B,)``.

        Returns:
            Projected embedding of shape ``(B, output_dim)``.
        """
        return self.projection(self.embedding(task_id))
