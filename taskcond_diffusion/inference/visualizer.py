"""
taskcond_diffusion.inference.visualizer
==========================================
Side-by-side visualization of degraded / restored / ground-truth images.

Saves image grids to PNG files and optionally returns PIL images for
display in Jupyter notebooks.

Public API::

    from taskcond_diffusion.inference.visualizer import Visualizer

Example
-------
>>> vis = Visualizer(output_dir="outputs/vis")
>>> vis.save_grid(degraded, restored, target, step=1000, prefix="denoise")
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Sequence

import torch

logger = logging.getLogger(__name__)

# Task-ID to readable name
_TASK_NAMES: dict[int, str] = {
    0: "denoise",
    1: "deblur",
    2: "superres",
    3: "lowlight",
}


class Visualizer:
    """Creates and saves visual comparison grids for model output inspection.

    Each row in the grid shows one sample as three columns:
    ``[Degraded Input | Restored Output | Ground Truth]``

    Parameters
    ----------
    output_dir : str | Path
        Directory where PNG files are saved (created if absent).
    max_samples : int
        Maximum number of samples (rows) per grid (default 8).
    nrow : int | None
        Columns per PIL ``make_grid`` call; if ``None``, uses
        ``3`` (one column per panel: input/output/target).

    Example
    -------
    >>> vis = Visualizer("outputs/vis")
    >>> vis.save_grid(degraded, restored, target, step=500)
    """

    def __init__(
        self,
        output_dir: str | Path = "outputs/vis",
        max_samples: int = 8,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = int(max_samples)

    # ------------------------------------------------------------------
    # Main API
    # ------------------------------------------------------------------

    def save_grid(
        self,
        degraded: torch.Tensor,
        restored: torch.Tensor,
        target: torch.Tensor | None = None,
        step: int = 0,
        prefix: str = "sample",
        task_ids: torch.Tensor | None = None,
    ) -> Path:
        """Save a side-by-side comparison grid to disk.

        Parameters
        ----------
        degraded : torch.Tensor
            Degraded input images, shape ``(B, C, H, W)``, values in
            ``[-1, 1]``.
        restored : torch.Tensor
            Model output/restored images, same shape.
        target : torch.Tensor | None
            Clean ground-truth images.  If provided, adds a third column.
        step : int
            Training step (used in filename).
        prefix : str
            Filename prefix (e.g. task name).
        task_ids : torch.Tensor | None
            Optional per-sample task IDs; used to annotate the filename.

        Returns
        -------
        Path
            Absolute path to the saved PNG file.
        """
        try:
            from torchvision.utils import make_grid  # type: ignore
            from PIL import Image as PILImage        # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Visualizer.save_grid requires 'torchvision' and 'Pillow'. "
                "Install with: pip install torchvision Pillow"
            ) from exc

        B = min(degraded.shape[0], self.max_samples)
        degraded = degraded[:B].detach().cpu()
        restored = restored[:B].detach().cpu()

        panels = [degraded, restored]
        if target is not None:
            panels.append(target[:B].detach().cpu())

        # Interleave panels so each triplet forms a row in the grid
        # Result order: [deg_0, res_0, tgt_0, deg_1, res_1, tgt_1, ...]
        interleaved = torch.stack(panels, dim=1).reshape(-1, *degraded.shape[1:])

        # Normalise from [-1, 1] to [0, 1]
        interleaved = (interleaved + 1.0) * 0.5
        interleaved = interleaved.clamp(0.0, 1.0)

        ncols = len(panels)  # 2 or 3
        grid  = make_grid(interleaved, nrow=ncols, padding=2, normalize=False)

        # Convert to PIL
        grid_np = (grid.permute(1, 2, 0).numpy() * 255).astype("uint8")
        pil_img = PILImage.fromarray(grid_np)

        task_str = ""
        if task_ids is not None:
            unique_tasks = sorted(set(task_ids[:B].tolist()))
            task_str = "_" + "_".join(_TASK_NAMES.get(t, str(t)) for t in unique_tasks)

        filename = f"{prefix}_{step:08d}{task_str}.png"
        out_path = self.output_dir / filename
        pil_img.save(out_path)
        logger.info("Saved visualization grid: %s", out_path)
        return out_path

    def make_grid_tensor(
        self,
        degraded: torch.Tensor,
        restored: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the interleaved grid as a ``(3, H, W)`` float tensor in [0, 1].

        Useful for logging to WandB or TensorBoard.

        Parameters
        ----------
        degraded, restored, target : torch.Tensor
            Image batches ``(B, C, H, W)`` in ``[-1, 1]``.

        Returns
        -------
        torch.Tensor
            Grid tensor ``(C, H', W')`` in ``[0, 1]``.
        """
        try:
            from torchvision.utils import make_grid  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "make_grid_tensor requires 'torchvision'. "
                "Install with: pip install torchvision"
            ) from exc

        B = min(degraded.shape[0], self.max_samples)
        panels = [degraded[:B].cpu(), restored[:B].cpu()]
        if target is not None:
            panels.append(target[:B].cpu())

        interleaved = torch.stack(panels, dim=1).reshape(-1, *degraded.shape[1:])
        interleaved = ((interleaved + 1.0) * 0.5).clamp(0, 1)
        return make_grid(interleaved, nrow=len(panels), padding=2, normalize=False)

    def __repr__(self) -> str:
        return (
            f"Visualizer("
            f"output_dir='{self.output_dir}', "
            f"max_samples={self.max_samples})"
        )
