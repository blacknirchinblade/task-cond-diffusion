"""
data.degradations.lowlight
===============================================
Synthetic low-light image degradation via gamma compression and
exposure reduction.

For real paired datasets (LOL, SID) the clean/dark pairs are loaded
directly from disk — this module provides the *synthetic* counterpart
used for data augmentation and cross-training.

References
----------
- "Deep Retinex Decomposition for Low-Light Enhancement",
  Wei et al., BMVC 2018. (LOL dataset / paired real low-light)
- "Learning to See in the Dark", Chen et al., CVPR 2018.
  (SID dataset / Sony + Fuji raw short-exposure pairs)
- "Unsupervised Enhancement of Low-Light Images from the Wild",
  Yang et al., TPAMI 2021. (LOL v2)

Example
-------
>>> cfg = OmegaConf.create({"gamma_min": 1.5, "gamma_max": 5.0,
...                          "exposure_min": 0.05, "exposure_max": 0.4})
>>> deg = LowLightDegradation(cfg)
>>> dark, meta = deg(normal_image)
>>> meta["gamma"]
3.2
"""

from __future__ import annotations

import random

import torch
from omegaconf import DictConfig


class LowLightDegradation:
    """Synthetic low-light degradation via gamma compression and exposure shift.

    The degradation pipeline::

        1. Gamma compression   : y = x^γ          (γ > 1 darkens the image)
        2. Colour jitter       : y *= exp(ΔR, ΔG, ΔB)  (per-channel noise)
        3. Exposure scale      : y *= α             (α ∈ [exposure_min, max])
        4. Additive Gaussian   : y += σ * ε         (dark-current noise)

    Parameters
    ----------
    cfg : DictConfig
        - ``gamma_min``      : float, min gamma value (default 1.5)
        - ``gamma_max``      : float, max gamma value (default 5.0)
        - ``gamma_fixed``    : float | None, fixed gamma for evaluation
        - ``exposure_min``   : float, min exposure scale (default 0.05)
        - ``exposure_max``   : float, max exposure scale (default 0.4)
        - ``exposure_fixed`` : float | None, fixed exposure for eval
        - ``dark_noise_sigma``: float, additive dark noise σ (default 0.01)
        - ``color_jitter``   : bool, apply per-channel colour noise (default True)

    Reference: LOL dataset (Wei et al., BMVC 2018); SID (Chen et al., CVPR 2018).
    """

    def __init__(self, cfg: DictConfig) -> None:
        gamma_range = cfg.get("gamma_range", None)
        if (
            gamma_range is not None
            and cfg.get("gamma_min") is None
            and cfg.get("gamma_max") is None
        ):
            self.gamma_min = float(gamma_range[0])
            self.gamma_max = float(gamma_range[1])
        else:
            self.gamma_min: float = float(cfg.get("gamma_min", 1.5))
            self.gamma_max: float = float(cfg.get("gamma_max", 5.0))
        self.gamma_fixed: float | None = (
            float(cfg.gamma_fixed) if cfg.get("gamma_fixed") is not None else None
        )

        exposure_range = cfg.get("exposure_range", None)
        if (
            exposure_range is not None
            and cfg.get("exposure_min") is None
            and cfg.get("exposure_max") is None
        ):
            self.exposure_min = float(exposure_range[0])
            self.exposure_max = float(exposure_range[1])
        else:
            self.exposure_min: float = float(cfg.get("exposure_min", 0.05))
            self.exposure_max: float = float(cfg.get("exposure_max", 0.40))
        self.exposure_fixed: float | None = (
            float(cfg.exposure_fixed)
            if cfg.get("exposure_fixed") is not None
            else None
        )

        self.dark_noise_sigma: float = float(cfg.get("dark_noise_sigma", 0.01))
        self.color_jitter: bool = bool(cfg.get("color_jitter", True))

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Synthesise a low-light version of a normal-exposure image.

        Parameters
        ----------
        image : torch.Tensor
            Normal-exposure image of shape ``(C, H, W)``, dtype float32,
            values in ``[0, 1]``.

        Returns
        -------
        dark : torch.Tensor
            Darkened image, same shape, clipped to ``[0, 1]``.
        metadata : dict
            ``{"gamma": float, "exposure": float, "degradation_type": "lowlight"}``
        """
        gamma = (
            self.gamma_fixed
            if self.gamma_fixed is not None
            else random.uniform(self.gamma_min, self.gamma_max)
        )
        exposure = (
            self.exposure_fixed
            if self.exposure_fixed is not None
            else random.uniform(self.exposure_min, self.exposure_max)
        )

        # Gamma compression (avoid log(0) with tiny epsilon)
        dark = (image.clamp(min=1e-8)) ** gamma

        # Per-channel colour jitter
        if self.color_jitter and image.shape[0] == 3:
            jitter = torch.randn(3, 1, 1, device=image.device) * 0.02
            dark = dark * (1.0 + jitter).clamp(0.5, 1.5)

        # Exposure scaling
        dark = dark * exposure

        # Additive dark-current Gaussian noise
        if self.dark_noise_sigma > 0:
            dark = dark + torch.randn_like(dark) * self.dark_noise_sigma

        dark = dark.clamp(0.0, 1.0)
        return dark, {
            "gamma": gamma,
            "exposure": exposure,
            "degradation_type": "lowlight",
        }

    def __repr__(self) -> str:
        return (
            f"LowLightDegradation("
            f"gamma=[{self.gamma_min}, {self.gamma_max}], "
            f"exposure=[{self.exposure_min}, {self.exposure_max}])"
        )
