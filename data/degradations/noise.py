"""
data.degradations.noise
============================================
Noise degradation operators applied online during training.

All operators:

- Accept a ``torch.Tensor`` image in ``[0, 1]`` (normalized, float32).
- Return ``(degraded_image, metadata)`` where ``metadata`` is a plain
  dict of degradation parameters (for logging / curriculum scheduling).
- Are fully configured from ``omegaconf.DictConfig`` — no hardcoded values.

References
----------
- Gaussian / Poisson / S&P: "Beyond a Gaussian Denoiser: Residual
  Learning of Deep CNN for Image Denoising", Zhang et al., IEEE TIP 2017.
  arXiv:1608.03981 (DnCNN)
- JPEG degradation: standard IJG JPEG compression via OpenCV.
- Noise-robust training motivation: PromptIR (Potlapalli et al. 2023),
  arXiv:2306.13090

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.create({"sigma_min": 10, "sigma_max": 50})
>>> deg = GaussianNoiseDegradation(cfg)
>>> noisy, meta = deg(clean_tensor)
>>> meta["sigma"]   # noise level used
25.3
"""

from __future__ import annotations

import io
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from PIL import Image


class GaussianNoiseDegradation:
    """Additive white Gaussian noise (AWGN) degradation.

    Applies::

        y = x + σ/255 * ε,   ε ~ N(0, I)

    where σ is uniformly sampled from ``[sigma_min, sigma_max]``.

    Parameters
    ----------
    cfg : DictConfig
        - ``sigma_min`` : float, minimum noise level (default 10)
        - ``sigma_max`` : float, maximum noise level (default 50)
        - ``sigma_fixed``: float | None, if set uses fixed σ (for eval)

    Reference: DnCNN, Zhang et al., IEEE TIP 2017. arXiv:1608.03981
    """

    def __init__(self, cfg: DictConfig) -> None:
        sigma_range = cfg.get("gaussian_noise_range", cfg.get("sigma_range", None))
        if (
            sigma_range is not None
            and cfg.get("sigma_min") is None
            and cfg.get("sigma_max") is None
        ):
            self.sigma_min = float(sigma_range[0])
            self.sigma_max = float(sigma_range[1])
        else:
            self.sigma_min: float = float(cfg.get("sigma_min", 10.0))
            self.sigma_max: float = float(cfg.get("sigma_max", 50.0))
        self.sigma_fixed: float | None = (
            float(cfg.sigma_fixed) if cfg.get("sigma_fixed") is not None else None
        )

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply Gaussian noise to an image.

        Parameters
        ----------
        image : torch.Tensor
            Clean image of shape ``(C, H, W)`` or ``(B, C, H, W)``,
            dtype ``float32``, values in ``[0, 1]``.

        Returns
        -------
        noisy : torch.Tensor
            Noisy image, same shape and dtype, clipped to ``[0, 1]``.
        metadata : dict
            ``{"sigma": float, "noise_type": "gaussian"}``
        """
        sigma = (
            self.sigma_fixed
            if self.sigma_fixed is not None
            else random.uniform(self.sigma_min, self.sigma_max)
        )

        noise = torch.randn_like(image) * (sigma / 255.0)
        noisy = (image + noise).clamp(0.0, 1.0)
        return noisy, {"sigma": sigma, "noise_type": "gaussian"}

    def __repr__(self) -> str:
        return (
            f"GaussianNoiseDegradation("
            f"sigma_min={self.sigma_min}, sigma_max={self.sigma_max})"
        )


class PoissonNoiseDegradation:
    """Poisson (shot) noise degradation.

    Models photon-counting noise in low-light camera sensors.
    Noise variance scales with signal intensity::

        y_i = Poisson(x_i * peak) / peak

    Parameters
    ----------
    cfg : DictConfig
        - ``peak_min``  : float, minimum photon peak (default 20)
        - ``peak_max``  : float, maximum photon peak (default 800)
        - ``peak_fixed``: float | None, fixed peak for evaluation

    Reference: "Unprocessing Images for Learned Raw Denoising",
    Brooks et al., CVPR 2019.
    """

    def __init__(self, cfg: DictConfig) -> None:
        peak_range = cfg.get("poisson_scale_range", None)
        if (
            cfg.get("poisson_peak") is not None
            and cfg.get("peak_min") is None
            and cfg.get("peak_max") is None
        ):
            self.peak_min = float(cfg.get("poisson_peak"))
            self.peak_max = float(cfg.get("poisson_peak"))
        elif (
            peak_range is not None
            and cfg.get("peak_min") is None
            and cfg.get("peak_max") is None
        ):
            self.peak_min = float(peak_range[0])
            self.peak_max = float(peak_range[1])
        else:
            self.peak_min: float = float(cfg.get("peak_min", 20.0))
            self.peak_max: float = float(cfg.get("peak_max", 800.0))
        self.peak_fixed: float | None = (
            float(cfg.peak_fixed) if cfg.get("peak_fixed") is not None else None
        )

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply Poisson noise to an image.

        Parameters
        ----------
        image : torch.Tensor
            Clean image ``(C, H, W)`` or ``(B, C, H, W)`` in ``[0, 1]``.

        Returns
        -------
        noisy : torch.Tensor
            Noisy image, same shape, clipped to ``[0, 1]``.
        metadata : dict
            ``{"peak": float, "noise_type": "poisson"}``
        """
        peak = (
            self.peak_fixed
            if self.peak_fixed is not None
            else random.uniform(self.peak_min, self.peak_max)
        )

        # Scale up, apply Poisson, scale back down
        scaled = (image * peak).clamp(min=0)
        noisy = torch.poisson(scaled) / peak
        noisy = noisy.clamp(0.0, 1.0)
        return noisy, {"peak": peak, "noise_type": "poisson"}

    def __repr__(self) -> str:
        return (
            f"PoissonNoiseDegradation("
            f"peak_min={self.peak_min}, peak_max={self.peak_max})"
        )


class SaltPepperDegradation:
    """Salt-and-pepper (impulse) noise degradation.

    Randomly sets pixels to 0 (pepper) or 1 (salt) with probability ``p``.

    Parameters
    ----------
    cfg : DictConfig
        - ``prob_min``: float, minimum corruption probability (default 0.01)
        - ``prob_max``: float, maximum corruption probability (default 0.10)
        - ``prob_fixed``: float | None, fixed probability for evaluation
    """

    def __init__(self, cfg: DictConfig) -> None:
        prob_range = cfg.get("salt_pepper_prob_range", None)
        if (
            cfg.get("salt_pepper_amount") is not None
            and cfg.get("prob_min") is None
            and cfg.get("prob_max") is None
        ):
            self.prob_min = float(cfg.get("salt_pepper_amount"))
            self.prob_max = float(cfg.get("salt_pepper_amount"))
        elif (
            prob_range is not None
            and cfg.get("prob_min") is None
            and cfg.get("prob_max") is None
        ):
            self.prob_min = float(prob_range[0])
            self.prob_max = float(prob_range[1])
        else:
            self.prob_min: float = float(cfg.get("prob_min", 0.01))
            self.prob_max: float = float(cfg.get("prob_max", 0.10))
        self.prob_fixed: float | None = (
            float(cfg.prob_fixed) if cfg.get("prob_fixed") is not None else None
        )

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply salt-and-pepper noise.

        Parameters
        ----------
        image : torch.Tensor
            Shape ``(C, H, W)`` or ``(B, C, H, W)`` in ``[0, 1]``.

        Returns
        -------
        noisy : torch.Tensor
            Same shape, clipped to ``[0, 1]``.
        metadata : dict
            ``{"prob": float, "noise_type": "salt_pepper"}``
        """
        prob = (
            self.prob_fixed
            if self.prob_fixed is not None
            else random.uniform(self.prob_min, self.prob_max)
        )

        noisy = image.clone()
        mask = torch.rand_like(image)
        noisy[mask < prob / 2.0] = 0.0        # pepper
        noisy[(mask >= prob / 2.0) & (mask < prob)] = 1.0  # salt
        return noisy, {"prob": prob, "noise_type": "salt_pepper"}

    def __repr__(self) -> str:
        return (
            f"SaltPepperDegradation("
            f"prob_min={self.prob_min}, prob_max={self.prob_max})"
        )


class JPEGDegradation:
    """JPEG compression artifacts degradation.

    Applies libjpeg compression to an image at a uniformly sampled
    quality factor, then decodes back to float tensor.

    Parameters
    ----------
    cfg : DictConfig
        - ``quality_min``: int, minimum JPEG quality (default 10)
        - ``quality_max``: int, maximum JPEG quality (default 95)
        - ``quality_fixed``: int | None, fixed quality for evaluation
    """

    def __init__(self, cfg: DictConfig) -> None:
        quality_range = cfg.get("jpeg_quality_range", None)
        if (
            quality_range is not None
            and cfg.get("quality_min") is None
            and cfg.get("quality_max") is None
        ):
            self.quality_min = int(quality_range[0])
            self.quality_max = int(quality_range[1])
        else:
            self.quality_min: int = int(cfg.get("quality_min", 10))
            self.quality_max: int = int(cfg.get("quality_max", 95))
        self.quality_fixed: int | None = (
            int(cfg.quality_fixed)
            if cfg.get("quality_fixed") is not None
            else None
        )

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply JPEG compression artifacts.

        Parameters
        ----------
        image : torch.Tensor
            Shape ``(C, H, W)`` in ``[0, 1]``, dtype float32.
            Batch dimension is *not* supported (PIL-based, applied per image).

        Returns
        -------
        degraded : torch.Tensor
            Same shape and dtype, clipped to ``[0, 1]``.
        metadata : dict
            ``{"quality": int, "noise_type": "jpeg"}``
        """
        quality = (
            self.quality_fixed
            if self.quality_fixed is not None
            else random.randint(self.quality_min, self.quality_max)
        )

        # Tensor → PIL → JPEG encode → PIL decode → Tensor
        img_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_np)

        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        pil_compressed = Image.open(buffer).convert("RGB")

        degraded_np = np.array(pil_compressed).astype(np.float32) / 255.0
        degraded = torch.from_numpy(degraded_np).permute(2, 0, 1).to(image.device)
        return degraded, {"quality": quality, "noise_type": "jpeg"}

    def __repr__(self) -> str:
        return (
            f"JPEGDegradation("
            f"quality_min={self.quality_min}, quality_max={self.quality_max})"
        )
