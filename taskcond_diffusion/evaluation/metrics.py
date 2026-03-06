"""
taskcond_diffusion.evaluation.metrics
========================================
Image quality metrics for restoration evaluation.

Implements PSNR and SSIM in pure PyTorch (no extra dependencies).
LPIPS is computed via the optional ``lpips`` package (lazy import).

References
----------
- PSNR: standard peak signal-to-noise ratio.
- SSIM (Wang et al., IEEE TIP 2004): structural similarity index.
  DOI:10.1109/TIP.2003.819861
- LPIPS (Zhang et al., CVPR 2018): learned perceptual image patch
  similarity. arXiv:1801.03924

Public API::

    from taskcond_diffusion.evaluation.metrics import (
        compute_psnr, compute_ssim, compute_lpips,
    )

Example
-------
>>> pred   = torch.rand(2, 3, 64, 64)    # values in [0, 1]
>>> target = torch.rand(2, 3, 64, 64)
>>> compute_psnr(pred, target).shape
torch.Size([2])
>>> compute_ssim(pred, target).shape
torch.Size([2])
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------

def compute_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    reduction: str = "none",
) -> torch.Tensor:
    """Compute Peak Signal-to-Noise Ratio per image.

    Parameters
    ----------
    pred : torch.Tensor
        Predicted image(s), shape ``(B, C, H, W)`` or ``(C, H, W)``.
        Values should be in ``[0, data_range]``.
    target : torch.Tensor
        Ground-truth image(s), same shape.
    data_range : float
        Maximum possible pixel value (default ``1.0``).  Use ``255.0``
        for uint8 images.
    reduction : str
        ``"none"`` → returns per-image PSNR of shape ``(B,)``.
        ``"mean"`` → returns scalar mean over the batch.

    Returns
    -------
    torch.Tensor
        PSNR value(s) in dB.

    Example
    -------
    >>> compute_psnr(torch.ones(2,3,4,4), torch.ones(2,3,4,4))
    tensor([inf, inf])
    """
    if pred.ndim == 3:
        pred   = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    B = pred.shape[0]
    mse = (pred - target).pow(2).view(B, -1).mean(dim=1)   # (B,)
    # Avoid log(0) for perfect predictions
    psnr = torch.where(
        mse == 0,
        torch.full_like(mse, float("inf")),
        10.0 * torch.log10(data_range ** 2 / mse),
    )

    if reduction == "mean":
        psnr = psnr[torch.isfinite(psnr)].mean() if torch.isfinite(psnr).any() else psnr.mean()
    return psnr


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------

def _gaussian_kernel_2d(
    kernel_size: int = 11,
    sigma: float = 1.5,
    channels: int = 1,
) -> torch.Tensor:
    """Create a 2-D Gaussian kernel replicated across *channels*."""
    coords = torch.arange(kernel_size, dtype=torch.float32)
    coords -= kernel_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    kernel = g[:, None] * g[None, :]          # (K, K)
    kernel = kernel.expand(channels, 1, kernel_size, kernel_size)
    return kernel.contiguous()


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    kernel_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    reduction: str = "none",
) -> torch.Tensor:
    """Compute Structural Similarity Index (SSIM) per image.

    Implements Wang et al. (IEEE TIP 2004) using a per-channel Gaussian
    luminance window.  Returns the mean SSIM map over channels and spatial
    positions, per image in the batch.

    Parameters
    ----------
    pred : torch.Tensor
        Predicted image(s), shape ``(B, C, H, W)`` or ``(C, H, W)``.
        Values in ``[0, data_range]``.
    target : torch.Tensor
        Ground-truth image(s), same shape.
    data_range : float
        Maximum pixel value (default ``1.0``).
    kernel_size : int
        Gaussian window size (default ``11``).
    sigma : float
        Gaussian standard deviation (default ``1.5``).
    k1, k2 : float
        SSIM stability constants (default Wang et al. values).
    reduction : str
        ``"none"`` → per-image tensor of shape ``(B,)``.
        ``"mean"`` → scalar.

    Returns
    -------
    torch.Tensor
        SSIM value(s) in ``[0, 1]``.

    Example
    -------
    >>> img = torch.rand(2, 3, 64, 64)
    >>> compute_ssim(img, img)
    tensor([1., 1.])
    """
    if pred.ndim == 3:
        pred   = pred.unsqueeze(0)
        target = target.unsqueeze(0)

    B, C, H, W = pred.shape
    kernel = _gaussian_kernel_2d(kernel_size, sigma, C).to(pred.device, pred.dtype)

    pad = kernel_size // 2
    pred_pad   = F.pad(pred,   [pad] * 4, mode="reflect")
    target_pad = F.pad(target, [pad] * 4, mode="reflect")

    # Compute local means
    mu_pred   = F.conv2d(pred_pad,   kernel, groups=C)  # (B, C, H, W)
    mu_target = F.conv2d(target_pad, kernel, groups=C)

    mu_pred_sq   = mu_pred.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_cross     = mu_pred * mu_target

    # Compute local variances and covariance
    sigma_pred_sq   = F.conv2d(pred_pad.pow(2),           kernel, groups=C) - mu_pred_sq
    sigma_target_sq = F.conv2d(target_pad.pow(2),         kernel, groups=C) - mu_target_sq
    sigma_cross     = F.conv2d(pred_pad * target_pad, kernel, groups=C) - mu_cross

    C1 = (k1 * data_range) ** 2
    C2 = (k2 * data_range) ** 2

    ssim_map = (
        (2.0 * mu_cross + C1) * (2.0 * sigma_cross + C2)
    ) / (
        (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
    )

    # Mean over spatial dims and channels → (B,)
    ssim_per_image = ssim_map.mean(dim=(1, 2, 3))

    if reduction == "mean":
        return ssim_per_image.mean()
    return ssim_per_image


# ---------------------------------------------------------------------------
# LPIPS
# ---------------------------------------------------------------------------

def compute_lpips(
    pred: torch.Tensor,
    target: torch.Tensor,
    net: str = "alex",
    reduction: str = "none",
) -> torch.Tensor:
    """Compute LPIPS perceptual distance (Zhang et al., CVPR 2018).

    Requires the ``lpips`` package.  If not installed, raises
    ``ImportError`` with an install instruction.

    Parameters
    ----------
    pred : torch.Tensor
        Predicted image(s), shape ``(B, 3, H, W)``, values in ``[-1, 1]``.
    target : torch.Tensor
        Ground-truth, same shape.
    net : str
        Backbone: ``"alex"`` (default), ``"vgg"``, or ``"squeeze"``.
    reduction : str
        ``"none"`` → per-image tensor ``(B,)``.
        ``"mean"`` → scalar.

    Returns
    -------
    torch.Tensor
        LPIPS distance(s).

    Raises
    ------
    ImportError
        If the ``lpips`` package is not installed.
    """
    try:
        import lpips as _lpips_lib  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "compute_lpips requires the 'lpips' package. "
            "Install with: pip install lpips"
        ) from exc

    loss_fn = _lpips_lib.LPIPS(net=net, verbose=False).to(pred.device)
    with torch.no_grad():
        dist = loss_fn(pred, target)   # (B, 1, 1, 1)
    dist = dist.squeeze()              # (B,) or scalar for B=1
    if dist.ndim == 0:
        dist = dist.unsqueeze(0)

    if reduction == "mean":
        return dist.mean()
    return dist
