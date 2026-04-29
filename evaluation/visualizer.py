"""Visualization utilities for image restoration results.

Generates publication-quality comparison grids, failure case panels,
and frequency spectrum visualizations.

Reference:
    - Palette (Saharia et al., SIGGRAPH 2022) for visual comparison format
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor

logger = logging.getLogger(__name__)


def tensor_to_numpy(tensor: Tensor, value_range: tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """Converts a CHW tensor to an HWC numpy array in [0, 1].

    Args:
        tensor: Image tensor of shape ``(C, H, W)``.
        value_range: Min and max of the tensor value range.

    Returns:
        Numpy array of shape ``(H, W, C)`` in ``[0, 1]``.
    """
    vmin, vmax = value_range
    img = tensor.detach().cpu().float()
    img = (img - vmin) / (vmax - vmin)
    img = torch.clamp(img, 0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def create_comparison_grid(
    degraded: Tensor,
    restored: Tensor,
    ground_truth: Tensor,
    task_name: str = "",
    value_range: tuple[float, float] = (-1.0, 1.0),
    num_samples: int = 4,
) -> Figure:
    """Creates a side-by-side comparison grid: Input | Restored | Ground Truth.

    Args:
        degraded: Degraded input images, shape ``(B, C, H, W)``.
        restored: Model output images, shape ``(B, C, H, W)``.
        ground_truth: Ground truth images, shape ``(B, C, H, W)``.
        task_name: Task name for the figure title.
        value_range: Tensor value range for normalization.
        num_samples: Number of samples to display.

    Returns:
        Matplotlib figure with the comparison grid.
    """
    n = min(num_samples, degraded.shape[0])
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))

    if n == 1:
        axes = axes[np.newaxis, :]

    titles = ["Input (Degraded)", "Restored (Ours)", "Ground Truth"]

    for i in range(n):
        images = [
            tensor_to_numpy(degraded[i], value_range),
            tensor_to_numpy(restored[i], value_range),
            tensor_to_numpy(ground_truth[i], value_range),
        ]
        for j, (img, title) in enumerate(zip(images, titles)):
            axes[i, j].imshow(img)
            if i == 0:
                axes[i, j].set_title(title, fontsize=12, fontweight="bold")
            axes[i, j].axis("off")

    fig.suptitle(
        f"Task: {task_name}" if task_name else "Comparison",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def create_frequency_comparison(
    restored: Tensor,
    ground_truth: Tensor,
    value_range: tuple[float, float] = (-1.0, 1.0),
    sample_idx: int = 0,
) -> Figure:
    """Visualizes the FFT magnitude spectrum of restored vs ground truth.

    Args:
        restored: Model output images, shape ``(B, C, H, W)``.
        ground_truth: Ground truth images, shape ``(B, C, H, W)``.
        value_range: Tensor value range.
        sample_idx: Index of the sample to visualize.

    Returns:
        Matplotlib figure comparing frequency spectra.
    """
    restored_np = tensor_to_numpy(restored[sample_idx], value_range)
    gt_np = tensor_to_numpy(ground_truth[sample_idx], value_range)

    restored_gray = np.mean(restored_np, axis=2)
    gt_gray = np.mean(gt_np, axis=2)

    restored_fft = np.fft.fftshift(np.fft.fft2(restored_gray))
    gt_fft = np.fft.fftshift(np.fft.fft2(gt_gray))

    restored_mag = np.log1p(np.abs(restored_fft))
    gt_mag = np.log1p(np.abs(gt_fft))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(restored_mag, cmap="viridis")
    axes[0].set_title("Restored FFT Magnitude", fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(gt_mag, cmap="viridis")
    axes[1].set_title("Ground Truth FFT Magnitude", fontweight="bold")
    axes[1].axis("off")

    diff_mag = np.abs(gt_mag - restored_mag)
    axes[2].imshow(diff_mag, cmap="hot")
    axes[2].set_title("Absolute Difference", fontweight="bold")
    axes[2].axis("off")

    fig.suptitle("Frequency Spectrum Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def save_figure(fig: Figure, path: str | Path, dpi: int = 300) -> None:
    """Saves a matplotlib figure to disk.

    Args:
        fig: Matplotlib figure to save.
        path: Output file path (.png, .pdf, etc.).
        dpi: Resolution in dots per inch.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
