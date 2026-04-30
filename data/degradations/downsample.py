"""
data.degradations.downsample
=================================================
Bicubic and area-average downsampling for super-resolution training.

Generates low-resolution (LR) / high-resolution (HR) pairs on-the-fly
according to the degradation protocol of SR3 / Real-ESRGAN:

    LR = downsample(HR, scale)

References
----------
- SR3: "Image Super-Resolution via Iterative Refinement",
  Saharia et al., TPAMI 2022. arXiv:2104.07636
- SwinIR: "Image Restoration Using Swin Transformer",
  Liang et al., ICCV 2021. arXiv:2108.10257
- Real-ESRGAN: Wang et al., ICCV Workshop 2021.

Example
-------
>>> cfg = OmegaConf.create({"scale": 4, "mode": "bicubic",
...                          "return_upsampled": True})
>>> deg = BicubicDownsampleDegradation(cfg)
>>> lr_upsampled, meta = deg(hr_image)
>>> meta["scale"]
4
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from omegaconf import DictConfig


class BicubicDownsampleDegradation:
    """Bicubic (or area-average) downsampling for super-resolution.

    Optionally returns the LR image upsampled back to the original HR
    resolution (as the model input in pixel-space SR models like SR3 / Palette).

    Parameters
    ----------
    cfg : DictConfig
        - ``scale``             : int, downscale factor (default 4)
        - ``mode``              : str, interpolation mode:
          ``"bicubic"`` | ``"bilinear"`` | ``"area"``  (default ``"bicubic"``)
        - ``return_upsampled``  : bool, if True upsample LR back to HR size
          (default True, required for channel-cat conditioning in SR3/Palette)
        - ``antialias``         : bool, apply anti-aliasing on downscale
          (default True)

    Reference: SR3 (Saharia et al., TPAMI 2022). arXiv:2104.07636
    """

    MODES = ("bicubic", "bilinear", "area")

    def __init__(self, cfg: DictConfig) -> None:
        scale_cfg = cfg.get("scale", cfg.get("scale_factor", None))
        if scale_cfg is None:
            self.scale_factors = [int(s) for s in cfg.get("scale_factors", [4])]
        else:
            self.scale_factors = [int(scale_cfg)]
        self.scale: int = self.scale_factors[0]
        self.mode: str = str(cfg.get("mode", cfg.get("downsampling", "bicubic")))
        self.return_upsampled: bool = bool(cfg.get("return_upsampled", True))
        self.antialias: bool = bool(cfg.get("antialias", True))

        if self.mode not in self.MODES:
            raise ValueError(
                f"Unknown mode '{self.mode}'. Choose from {self.MODES}."
            )

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Downsample an image by ``scale`` and optionally upsample back.

        Parameters
        ----------
        image : torch.Tensor
            HR image of shape ``(C, H, W)`` in ``[0, 1]``, dtype float32.
            ``H`` and ``W`` must be divisible by ``scale``.

        Returns
        -------
        out : torch.Tensor
            If ``return_upsampled=True``: LR image upsampled to ``(C, H, W)``.
            If ``return_upsampled=False``: LR image of shape
            ``(C, H//scale, W//scale)``.
        metadata : dict
            ``{"scale": int, "mode": str, "lr_size": (H//s, W//s),
               "degradation_type": "superres"}``
        """
        scale = random.choice(self.scale_factors)
        C, H, W = image.shape
        lr_h, lr_w = H // scale, W // scale

        # Add batch dim for F.interpolate
        image_4d = image.unsqueeze(0)  # (1, C, H, W)

        # Antialias only supported for bicubic/bilinear in newer PyTorch
        downscale_kwargs: dict = {"mode": self.mode}
        if self.mode in ("bicubic", "bilinear"):
            downscale_kwargs["antialias"] = self.antialias
        elif self.mode == "area":
            pass  # area mode doesn't support antialias argument

        lr = F.interpolate(image_4d, size=(lr_h, lr_w), **downscale_kwargs)

        if self.return_upsampled:
            out = F.interpolate(lr, size=(H, W), mode="bicubic",
                                antialias=self.antialias)
            out = out.squeeze(0).clamp(0.0, 1.0)
        else:
            out = lr.squeeze(0).clamp(0.0, 1.0)

        return out, {
            "scale": scale,
            "mode": self.mode,
            "lr_size": (lr_h, lr_w),
            "degradation_type": "superres",
        }

    def __repr__(self) -> str:
        return (
            f"BicubicDownsampleDegradation("
            f"scale={self.scale}, mode='{self.mode}', "
            f"return_upsampled={self.return_upsampled})"
        )
