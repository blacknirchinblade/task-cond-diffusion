"""Image quality metrics for restoration evaluation.

All metrics normalise images to [0, 1] before computation so that results
are directly comparable with published benchmarks.  Callers are responsible
for passing already-[0,1]-normalised tensors; the helper
:func:`to_01` can be used to convert from any ``[vmin, vmax]`` range.

Metrics provided
----------------
- :func:`to_01`           — range normalisation helper
- :func:`mae_batch`       — per-image Mean Absolute Error
- :func:`psnr_batch`      — per-image PSNR (RGB)
- :func:`ssim_batch`      — per-image SSIM (RGB)
- :func:`rgb_to_y`        — BT.601 luminance extraction
- :func:`psnr_y_batch`    — per-image PSNR on Y channel (standard for SR)
- :func:`ssim_y_batch`    — per-image SSIM on Y channel (standard for SR)
- :class:`LPIPSMetric`    — perceptual similarity (AlexNet backbone)

References
----------
- Wang et al., "Image quality assessment: from error visibility to structural
  similarity", IEEE TIP 2004. (SSIM)
- Zhang et al., "The unreasonable effectiveness of deep features as a
  perceptual metric", CVPR 2018. (LPIPS)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate(pred: Tensor, tgt: Tensor, name: str) -> None:
    """Raise if shapes or devices differ."""
    if pred.shape != tgt.shape:
        raise ValueError(f"{name}: shape mismatch {pred.shape} vs {tgt.shape}")
    if pred.device != tgt.device:
        raise ValueError(f"{name}: device mismatch {pred.device} vs {tgt.device}")
    if pred.ndim != 4:
        raise ValueError(f"{name}: expected (B,C,H,W), got {pred.ndim}D")


def to_01(img: Tensor, vmin: float = -1.0, vmax: float = 1.0) -> Tensor:
    """Linearly map *img* from ``[vmin, vmax]`` → ``[0, 1]``.

    Args:
        img:  Tensor in ``[vmin, vmax]``, any shape.
        vmin: Source minimum value (default ``-1.0``).
        vmax: Source maximum value (default ``1.0``).

    Returns:
        Tensor of the same shape clamped to ``[0, 1]``.
    """
    return torch.clamp((img - vmin) / (vmax - vmin), 0.0, 1.0)


# ---------------------------------------------------------------------------
# MAE
# ---------------------------------------------------------------------------

def mae_batch(predicted: Tensor, target: Tensor) -> Tensor:
    """Per-image Mean Absolute Error.

    Args:
        predicted: ``(B, C, H, W)`` in ``[0, 1]``.
        target:    ``(B, C, H, W)`` in ``[0, 1]``.

    Returns:
        ``(B,)`` MAE values.
    """
    _validate(predicted, target, "mae_batch")
    return torch.mean(torch.abs(predicted - target), dim=[1, 2, 3])


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------

def psnr_batch(
    predicted: Tensor,
    target: Tensor,
    data_range: float = 1.0,
) -> Tensor:
    """Per-image Peak Signal-to-Noise Ratio.

    Args:
        predicted:  ``(B, C, H, W)``.
        target:     ``(B, C, H, W)``.
        data_range: Pixel value range (``1.0`` for ``[0,1]`` inputs —
                    the standard for benchmark comparison).

    Returns:
        ``(B,)`` PSNR values in dB.
    """
    _validate(predicted, target, "psnr_batch")
    mse = torch.mean((predicted - target) ** 2, dim=[1, 2, 3])
    return 10.0 * torch.log10(data_range ** 2 / (mse + 1e-10))


def psnr(
    predicted: Tensor,
    target: Tensor,
    data_range: float = 1.0,
) -> Tensor:
    """Mean PSNR over a batch (scalar).  See :func:`psnr_batch` for details."""
    return psnr_batch(predicted, target, data_range=data_range).mean()


# ---------------------------------------------------------------------------
# SSIM helpers
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d(size: int, sigma: float) -> Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _gaussian_kernel_2d(size: int, sigma: float, channels: int) -> Tensor:
    k1d = _gaussian_kernel_1d(size, sigma)
    k2d = (k1d.unsqueeze(0) * k1d.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
    return k2d.repeat(channels, 1, 1, 1)


def _ssim_single(
    predicted: Tensor,
    target: Tensor,
    data_range: float,
    window_size: int,
    sigma: float,
    kernel: Optional[Tensor],
) -> Tensor:
    """Compute SSIM for a single image pair ``(1, C, H, W)``."""
    C = predicted.shape[1]
    if kernel is None:
        kernel = _gaussian_kernel_2d(window_size, sigma, C).to(
            device=predicted.device, dtype=predicted.dtype
        )

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    pad = window_size // 2

    mu_x  = F.conv2d(predicted,     kernel, padding=pad, groups=C)
    mu_y  = F.conv2d(target,         kernel, padding=pad, groups=C)
    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sx2 = F.conv2d(predicted ** 2, kernel, padding=pad, groups=C) - mu_x2
    sy2 = F.conv2d(target    ** 2, kernel, padding=pad, groups=C) - mu_y2
    sxy = F.conv2d(predicted * target, kernel, padding=pad, groups=C) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sxy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sx2 + sy2 + C2)
    return (num / den).mean()


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------

def ssim_batch(
    predicted: Tensor,
    target: Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Tensor:
    """Per-image Structural Similarity Index.

    Fully vectorized batch implementation using batched 2D convolution.

    Args:
        predicted:   ``(B, C, H, W)`` in ``[0, 1]``.
        target:      ``(B, C, H, W)`` in ``[0, 1]``.
        data_range:  Pixel value range (``1.0`` for ``[0,1]`` inputs).
        window_size: Gaussian window size (default 11, Wang et al. 2004).
        sigma:       Gaussian sigma (default 1.5).

    Returns:
        ``(B,)`` SSIM values in ``[0, 1]`` (higher is better).
    """
    _validate(predicted, target, "ssim_batch")
    C = predicted.shape[1]
    kernel = _gaussian_kernel_2d(window_size, sigma, C).to(
        device=predicted.device, dtype=predicted.dtype
    )
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    pad = window_size // 2

    # Fully batched convolution — no Python loop over batch items
    mu_x  = F.conv2d(predicted,     kernel, padding=pad, groups=C)
    mu_y  = F.conv2d(target,        kernel, padding=pad, groups=C)
    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sx2 = F.conv2d(predicted ** 2, kernel, padding=pad, groups=C) - mu_x2
    sy2 = F.conv2d(target    ** 2, kernel, padding=pad, groups=C) - mu_y2
    sxy = F.conv2d(predicted * target, kernel, padding=pad, groups=C) - mu_xy

    num = (2 * mu_xy + C1) * (2 * sxy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sx2 + sy2 + C2)

    # Per-image mean over spatial dimensions (H, W)
    return (num / den).mean(dim=[1, 2, 3])


def ssim(
    predicted: Tensor,
    target: Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Tensor:
    """Mean SSIM over a batch (scalar).  See :func:`ssim_batch` for details."""
    return ssim_batch(predicted, target, data_range=data_range,
                      window_size=window_size, sigma=sigma).mean()


# ---------------------------------------------------------------------------
# Y-channel metrics (standard for super-resolution benchmarks)
# ---------------------------------------------------------------------------

def rgb_to_y(img: Tensor) -> Tensor:
    """Extract luminance (Y) channel from an RGB image using BT.601.

    Args:
        img: ``(B, 3, H, W)`` or ``(3, H, W)`` in ``[0, 1]``.
             If the channel dimension is already 1, returns *img* unchanged.

    Returns:
        Tensor with channel dim = 1, same spatial shape, in ``[0, 1]``.
    """
    if img.shape[-3] == 1:
        return img
    r = img[..., 0:1, :, :]
    g = img[..., 1:2, :, :]
    b = img[..., 2:3, :, :]
    # BT.601 luminance coefficients
    return 0.299 * r + 0.587 * g + 0.114 * b


def psnr_y_batch(
    predicted: Tensor,
    target: Tensor,
    data_range: float = 1.0,
) -> Tensor:
    """Per-image PSNR on the Y (luminance) channel.

    This is the standard metric reported in super-resolution papers
    (EDSR, RCAN, SwinIR, etc.).  Input tensors must be in ``[0, 1]``.

    Args:
        predicted:  ``(B, 3, H, W)`` or ``(B, 1, H, W)`` in ``[0, 1]``.
        target:     same shape as *predicted*.
        data_range: should be ``1.0`` when inputs are ``[0, 1]``.

    Returns:
        ``(B,)`` PSNR-Y values in dB.
    """
    _validate(predicted, target, "psnr_y_batch")
    return psnr_batch(rgb_to_y(predicted), rgb_to_y(target), data_range=data_range)


def ssim_y_batch(
    predicted: Tensor,
    target: Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> Tensor:
    """Per-image SSIM on the Y (luminance) channel.

    Standard metric for super-resolution benchmarks.
    Input tensors must be in ``[0, 1]``.

    Returns:
        ``(B,)`` SSIM-Y values.
    """
    _validate(predicted, target, "ssim_y_batch")
    return ssim_batch(rgb_to_y(predicted), rgb_to_y(target),
                      data_range=data_range, window_size=window_size, sigma=sigma)


# ---------------------------------------------------------------------------
# LPIPS
# ---------------------------------------------------------------------------

class LPIPSMetric:
    """Learned Perceptual Image Patch Similarity (LPIPS).

    Lazy-initialises the LPIPS model on first call.

    Args:
        net: Backbone network (``"alex"`` (default), ``"vgg"``, ``"squeeze"``).

    Note:
        LPIPS expects inputs in ``[-1, 1]``.  Pass the original model outputs
        (before ``to_01`` normalisation) or convert back with
        ``img * 2 - 1``.
    """

    def __init__(self, net: str = "alex") -> None:
        self.net_name = net
        self._model: Optional[object] = None

    def _ensure_model(self, device: torch.device) -> None:
        if self._model is None:
            import lpips  # noqa: PLC0415
            self._model = lpips.LPIPS(net=self.net_name).to(device)
            self._model.eval()

    @torch.no_grad()
    def __call__(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute per-image LPIPS distance.

        Args:
            predicted: ``(B, C, H, W)`` in ``[-1, 1]``.
            target:    ``(B, C, H, W)`` in ``[-1, 1]``.

        Returns:
            ``(B,)`` LPIPS distances (lower is better).
        """
        self._ensure_model(predicted.device)
        return self._model(predicted, target).squeeze()  # (B,) or scalar
