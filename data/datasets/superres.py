"""
data.datasets.superres
===========================================
Super-Resolution dataset: DIV2K, Flickr2K, Set5, Set14, Urban100, BSDS100.

High-resolution images are loaded and downsampled on-the-fly via
:class:`~data.degradations.downsample.BicubicDownsampleDegradation`.

References
----------
- DIV2K: "NTIRE 2017 Challenge on Single Image Super-Resolution",
  Agustsson & Timofte, CVPR Workshop 2017.
- SR3: "Image Super-Resolution via Iterative Refinement",
  Saharia et al., TPAMI 2022. arXiv:2104.07636
- SwinIR: "Image Restoration Using Swin Transformer",
  Liang et al., ICCV 2021. arXiv:2108.10257

Expected directory structure::

    superres/
      DIV2K/
        train/HR/   *.png
        val/HR/     *.png
      Set5/         *.png
      Set14/        *.png
      Urban100/     *.png

Example
-------
>>> cfg = OmegaConf.create({"root": "datasets/superres/DIV2K",
...                          "split": "train", "patch_size": 256,
...                          "scale": 4, "mode": "bicubic"})
>>> ds = SuperResDataset(cfg)
>>> sample = ds[0]  # {"clean": HR Tensor, "degraded": LR-up Tensor, "task_id": 2}
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig

from data.datasets.base import BaseRestorationDataset
from data.degradations.pipeline import DegradationPipeline


class SuperResDataset(BaseRestorationDataset):
    """Super-resolution dataset for DIV2K, Flickr2K, and standard benchmarks.

    Parameters
    ----------
    cfg : DictConfig
        Must contain:

        - ``root``   : str, folder containing HR ``.png`` images.
        - ``split``  : str, ``"train"`` | ``"val"`` | ``"test"``.
        - ``scale``  : int, downscale factor (default 4).
        - ``mode``   : str, interpolation mode (default ``"bicubic"``).
        - ``return_upsampled`` : bool, return LR upsampled to HR resolution
          (required for channel-cat conditioning in SR3/Palette, default True).
    """

    TASK_ID: int = 2

    def __init__(self, cfg: DictConfig, split: str | None = None) -> None:
        self._task_id: int = int(cfg.get("task_id", self.TASK_ID))
        self._pipeline = DegradationPipeline.build(
            "superres", cfg.get("degradation", cfg)
        )
        super().__init__(cfg, split)

    @property
    def task_id(self) -> int:
        return self._task_id

    def _setup(self) -> None:
        """Recursively find all HR images under ``root``.

        Supports ``extra_roots`` config key (list of additional HR image
        directories) to augment training data (e.g. Flickr2K, OST).
        Extra roots are silently skipped if the directory does not exist.
        """
        if not self.root.exists():
            raise FileNotFoundError(
                f"SuperResDataset: root not found: {self.root}. "
                "Download DIV2K from scripts/download_datasets.sh."
            )

        self.image_paths = self._glob_images(self.root)

        if not self.image_paths:
            raise RuntimeError(
                f"SuperResDataset: no images found in {self.root}."
            )

        # Append extra training roots (Flickr2K, OST, etc.)
        if self.split == "train":
            for extra in list(self.cfg.get("extra_roots", []) or []):
                extra_path = Path(str(extra))
                if extra_path.exists():
                    self.image_paths.extend(self._glob_images(extra_path))
                # silently skip missing extra roots

        # Append extra test benchmark roots (Set5, Set14, Urban100, BSDS100)
        if self.split == "test":
            for extra in list(self.cfg.get("extra_test_roots", []) or []):
                extra_path = Path(str(extra))
                if extra_path.exists():
                    self.image_paths.extend(self._glob_images(extra_path))

    def _load_pair(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Load HR image and generate LR on-the-fly.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        clean : torch.Tensor
            HR image, shape ``(C, H, W)``, values in ``[0, 1]``.
        degraded : torch.Tensor
            LR image (upsampled back to HR resolution if
            ``return_upsampled=True``), same shape as ``clean``.
        metadata : dict
            ``{"scale": int, "mode": str, ...}``
        """
        hr = self._load_image(self.image_paths[idx])

        # Ensure spatial dimensions are divisible by scale
        scale = int(self.cfg.get("scale", 4))
        _, H, W = hr.shape
        H = (H // scale) * scale
        W = (W // scale) * scale
        hr = hr[:, :H, :W]

        lr_upsampled, meta = self._pipeline(hr)
        return hr, lr_upsampled, meta

    def __repr__(self) -> str:
        return (
            f"SuperResDataset("
            f"split='{self.split}', "
            f"n={len(self)}, "
            f"scale={self.cfg.get('scale', 4)}×, "
            f"root='{self.root}')"
        )
