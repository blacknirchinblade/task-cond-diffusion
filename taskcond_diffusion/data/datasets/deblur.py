"""
taskcond_diffusion.data.datasets.deblur
=========================================
Deblurring dataset: GoPro (Nah et al., CVPR 2017) and HIDE.

For real GoPro pairs, sharp/blur images are loaded from disk.
For synthetic training, motion-blur is applied on-the-fly via
:class:`~taskcond_diffusion.data.degradations.blur.MotionBlurDegradation`.

References
----------
- "Deep Multi-Scale Convolutional Neural Network for Dynamic Scene
  Deblurring", Nah et al., CVPR 2017. (GoPro benchmark)
- "Human-Aware Motion Deblurring", Shen et al., ICCV 2019. (HIDE dataset)
- "Multi-Scale Progressive Fusion Network for Single Image Motion
  Deblurring", Cho et al., CVPR 2021.

Expected directory structure::

    GoPro/
      train/
        sharp/   *.png
        blur/    *.png
      test/
        sharp/   *.png
        blur/    *.png

Example
-------
>>> cfg = OmegaConf.create({"root": "datasets/deblur/GoPro",
...                          "split": "train", "patch_size": 256,
...                          "blur_type": "real"})
>>> ds = DeblurDataset(cfg)
>>> sample = ds[0]   # {"clean": Tensor, "degraded": Tensor, "task_id": 1}
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig

from taskcond_diffusion.data.datasets.base import BaseRestorationDataset
from taskcond_diffusion.data.degradations.pipeline import DegradationPipeline


class DeblurDataset(BaseRestorationDataset):
    """Deblurring dataset for GoPro and HIDE.

    Parameters
    ----------
    cfg : DictConfig
        Must contain:

        - ``root``      : str, dataset root (contains ``train/`` and ``test/``
          with ``sharp/`` and ``blur/`` subfolders for real pairs).
        - ``split``     : str, ``"train"`` | ``"test"``.
        - ``blur_type`` : str, ``"real"`` (load GoPro pairs from disk) |
          ``"motion"`` (synthetic motion blur on-the-fly).
    """

    TASK_ID: int = 1

    def __init__(self, cfg: DictConfig, split: str | None = None) -> None:
        self.blur_type: str = str(cfg.get("blur_type", "real"))
        self._pipeline = DegradationPipeline.build(
            "deblur", cfg.get("degradation", cfg)
        )
        super().__init__(cfg, split)

    @property
    def task_id(self) -> int:
        return self.TASK_ID

    def _setup(self) -> None:
        """Find sharp images; for real pairs also index blur images."""
        split_dir = self.root / self.split   # e.g. GoPro/train/

        if self.blur_type == "real":
            sharp_dir = split_dir / "sharp"
            blur_dir = split_dir / "blur"

            if not sharp_dir.exists():
                raise FileNotFoundError(
                    f"DeblurDataset: sharp dir not found: {sharp_dir}. "
                    "Download GoPro from scripts/download_datasets.sh."
                )

            self.image_paths = self._glob_images(sharp_dir)
            self._blur_paths = self._glob_images(blur_dir)

            if len(self._blur_paths) != len(self.image_paths):
                raise RuntimeError(
                    f"DeblurDataset: sharp/blur count mismatch "
                    f"({len(self.image_paths)} vs {len(self._blur_paths)})."
                )
        else:
            # Synthetic blur: load any clean images from ``root/``
            if not self.root.exists():
                raise FileNotFoundError(
                    f"DeblurDataset source dir not found: {self.root}"
                )
            self.image_paths = self._glob_images(self.root)

    def _load_pair(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Load a sharp/blurred pair at index ``idx``."""
        clean = self._load_image(self.image_paths[idx])

        if self.blur_type == "real":
            degraded = self._load_image(self._blur_paths[idx])
            meta = {"blur_type": "real_gopro"}
        else:
            degraded, meta = self._pipeline(clean)

        return clean, degraded, meta

    def __repr__(self) -> str:
        return (
            f"DeblurDataset("
            f"split='{self.split}', "
            f"n={len(self)}, "
            f"blur_type='{self.blur_type}', "
            f"root='{self.root}')"
        )
