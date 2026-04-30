"""
data.degradations.blur
==========================================
Motion-blur and Gaussian-blur degradation operators.

References
----------
- "Deep Multi-Scale Convolutional Neural Network for Dynamic Scene
  Deblurring", Nah et al., CVPR 2017. (GoPro dataset / motion blur protocol)
- Kornia ``geometry.transform`` for differentiable kernel convolution.

Example
-------
>>> cfg = OmegaConf.create({"kernel_min": 13, "kernel_max": 31,
...                          "blur_type": "motion"})
>>> deg = MotionBlurDegradation(cfg)
>>> blurred, meta = deg(sharp_image)
>>> meta["kernel_size"]
21
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from omegaconf import DictConfig


class MotionBlurDegradation:
    """Random linear motion blur using synthetic streak kernels.

    Generates a random 1-D motion blur kernel at a random angle and
    length, then convolves it with the image via depth-wise 2-D conv.

    Parameters
    ----------
    cfg : DictConfig
        - ``kernel_min`` : int, minimum kernel size (odd, default 13)
        - ``kernel_max`` : int, maximum kernel size (odd, default 31)
        - ``angle_range``: float, max rotation angle in degrees (default 180)

    Reference: Nah et al., CVPR 2017 (GoPro deblurring benchmark).
    """

    def __init__(self, cfg: DictConfig) -> None:
        kernel_range = cfg.get("kernel_size_range", None)
        if (
            kernel_range is not None
            and cfg.get("kernel_min") is None
            and cfg.get("kernel_max") is None
        ):
            self.kernel_min = int(kernel_range[0])
            self.kernel_max = int(kernel_range[1])
        else:
            self.kernel_min: int = int(cfg.get("kernel_min", 13))
            self.kernel_max: int = int(cfg.get("kernel_max", 31))
        angle_cfg = cfg.get("angle_range", 180.0)
        if isinstance(angle_cfg, (list, tuple)) or (
            hasattr(angle_cfg, "__len__") and not isinstance(angle_cfg, str)
        ):
            self.angle_min = float(angle_cfg[0])
            self.angle_max = float(angle_cfg[1])
        else:
            self.angle_min = 0.0
            self.angle_max = float(angle_cfg)

        # Ensure kernel sizes are odd
        if self.kernel_min % 2 == 0:
            self.kernel_min += 1
        if self.kernel_max % 2 == 0:
            self.kernel_max += 1

    def _make_motion_kernel(
        self, kernel_size: int, angle: float
    ) -> torch.Tensor:
        """Create a 1-D streak motion blur kernel of given size and angle.

        Parameters
        ----------
        kernel_size : int
            Odd integer; determines the kernel spatial footprint.
        angle : float
            Rotation angle in degrees.

        Returns
        -------
        torch.Tensor
            Normalised 2-D kernel of shape ``(kernel_size, kernel_size)``.
        """
        kernel = torch.zeros(kernel_size, kernel_size)
        center = kernel_size // 2

        # Draw a line through the centre at the given angle
        angle_rad = math.radians(angle)
        for i in range(kernel_size):
            offset = i - center
            x = int(round(center + offset * math.cos(angle_rad)))
            y = int(round(center + offset * math.sin(angle_rad)))
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0

        s = kernel.sum()
        if s > 0:
            kernel /= s
        else:
            kernel[center, center] = 1.0

        return kernel

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply random motion blur to an image.

        Parameters
        ----------
        image : torch.Tensor
            Shape ``(C, H, W)`` in ``[0, 1]``, dtype float32.

        Returns
        -------
        blurred : torch.Tensor
            Same shape, clipped to ``[0, 1]``.
        metadata : dict
            ``{"kernel_size": int, "angle": float, "blur_type": "motion"}``
        """
        # Sample random odd kernel size
        k = random.randrange(self.kernel_min, self.kernel_max + 1, 2)
        angle = random.uniform(self.angle_min, self.angle_max)

        kernel = self._make_motion_kernel(k, angle).to(image.device)

        # Apply depth-wise convolution per channel
        C = image.shape[0]
        # Shape: (C, 1, H, W) for groups convolution
        image_4d = image.unsqueeze(0)   # (1, C, H, W)
        kernel_4d = kernel.view(1, 1, k, k).repeat(C, 1, 1, 1)   # (C, 1, k, k)

        pad = k // 2
        blurred = F.conv2d(image_4d, kernel_4d, padding=pad, groups=C)
        blurred = blurred.squeeze(0).clamp(0.0, 1.0)

        return blurred, {"kernel_size": k, "angle": angle, "blur_type": "motion"}

    def __repr__(self) -> str:
        return (
            f"MotionBlurDegradation("
            f"kernel_min={self.kernel_min}, kernel_max={self.kernel_max}, "
            f"angle_range=[{self.angle_min}, {self.angle_max}]°)"
        )


class GaussianBlurDegradation:
    """Isotropic Gaussian blur degradation.

    Parameters
    ----------
    cfg : DictConfig
        - ``sigma_min`` : float, min Gaussian σ in pixels (default 0.5)
        - ``sigma_max`` : float, max Gaussian σ in pixels (default 5.0)
        - ``sigma_fixed``: float | None, fixed σ for evaluation
    """

    def __init__(self, cfg: DictConfig) -> None:
        sigma_range = cfg.get("sigma_range", None)
        if (
            sigma_range is not None
            and cfg.get("sigma_min") is None
            and cfg.get("sigma_max") is None
        ):
            self.sigma_min = float(sigma_range[0])
            self.sigma_max = float(sigma_range[1])
        else:
            self.sigma_min: float = float(cfg.get("sigma_min", 0.5))
            self.sigma_max: float = float(cfg.get("sigma_max", 5.0))
        self.sigma_fixed: float | None = (
            float(cfg.sigma_fixed) if cfg.get("sigma_fixed") is not None else None
        )

    def _make_gaussian_kernel(self, sigma: float) -> torch.Tensor:
        """Create a 2-D Gaussian kernel.

        Parameters
        ----------
        sigma : float
            Standard deviation in pixels.

        Returns
        -------
        torch.Tensor
            Normalised Gaussian kernel, shape ``(ks, ks)``.
        """
        ks = max(int(6 * sigma + 1), 3)
        ks = ks if ks % 2 == 1 else ks + 1  # ensure odd

        x = torch.arange(ks, dtype=torch.float32) - ks // 2
        g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        kernel_2d = g.unsqueeze(1) * g.unsqueeze(0)
        return kernel_2d / kernel_2d.sum()

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply Gaussian blur to an image.

        Parameters
        ----------
        image : torch.Tensor
            Shape ``(C, H, W)`` in ``[0, 1]``.

        Returns
        -------
        blurred : torch.Tensor
            Same shape, clipped to ``[0, 1]``.
        metadata : dict
            ``{"sigma": float, "blur_type": "gaussian"}``
        """
        sigma = (
            self.sigma_fixed
            if self.sigma_fixed is not None
            else random.uniform(self.sigma_min, self.sigma_max)
        )

        kernel = self._make_gaussian_kernel(sigma).to(image.device)
        ks = kernel.shape[0]
        C = image.shape[0]

        kernel_4d = kernel.view(1, 1, ks, ks).repeat(C, 1, 1, 1)
        pad = ks // 2
        blurred = F.conv2d(image.unsqueeze(0), kernel_4d, padding=pad, groups=C)
        blurred = blurred.squeeze(0).clamp(0.0, 1.0)

        return blurred, {"sigma": sigma, "blur_type": "gaussian"}

    def __repr__(self) -> str:
        return (
            f"GaussianBlurDegradation("
            f"sigma_min={self.sigma_min}, sigma_max={self.sigma_max})"
        )
