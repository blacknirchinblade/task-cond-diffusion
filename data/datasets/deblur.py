"""
data.datasets.deblur
=========================================
Deblurring dataset: GoPro (Nah et al., CVPR 2017) and HIDE.

For real GoPro pairs, sharp/blur images are loaded from disk.
For synthetic training, motion-blur is applied on-the-fly via
:class:`~data.degradations.blur.MotionBlurDegradation`.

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

from data.datasets.base import BaseRestorationDataset
from data.degradations.pipeline import DegradationPipeline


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
        self._task_id: int = int(cfg.get("task_id", self.TASK_ID))
        self.blur_type: str = str(cfg.get("blur_type", "real"))
        self._pipeline = DegradationPipeline.build(
            "deblur", cfg.get("degradation", cfg)
        )
        super().__init__(cfg, split)

    @property
    def task_id(self) -> int:
        return self._task_id

    def _setup(self) -> None:
        """Find sharp images; for real pairs also index blur images.

        Supports ``extra_roots`` config key (list of additional dataset roots
        in the same paired format: extra_root/sharp/ + extra_root/blur/).
        Extra roots are silently skipped if the directory does not exist.

        Handles both flat structure (sharp/ + blur/) and GoPro-style
        scene subdirectories (GOPR*/sharp/ + GOPR*/blur_gamma/).
        """
        split_dir = self.root / self.split   # e.g. GoPro/train/

        if self.blur_type == "real":
            sharp_dir = split_dir / "sharp"
            blur_dir = split_dir / "blur"

            # Handle GoPro scene subdirectory structure (GOPR*/sharp/ + GOPR*/blur_gamma/)
            if not sharp_dir.exists():
                # Check for scene subdirs
                scene_dirs = sorted(split_dir.glob("GOPR*"))
                if scene_dirs:
                    self.image_paths = []
                    self._blur_paths = []
                    for scene in scene_dirs:
                        s = scene / "sharp"
                        b = scene / "blur"
                        if not b.exists():
                            b = scene / "blur_gamma"
                        if s.exists() and b.exists():
                            self.image_paths.extend(self._glob_images(s))
                            self._blur_paths.extend(self._glob_images(b))
                    # Sort both by base name for alignment
                    self.image_paths = sorted(self.image_paths, key=lambda p: p.name)
                    self._blur_paths = sorted(self._blur_paths, key=lambda p: p.name)

                    if len(self._blur_paths) != len(self.image_paths):
                        raise RuntimeError(
                            f"DeblurDataset: sharp/blur count mismatch "
                            f"({len(self.image_paths)} vs {len(self._blur_paths)})."
                        )
                else:
                    raise FileNotFoundError(
                        f"DeblurDataset: sharp dir not found: {sharp_dir}. "
                        "Download GoPro from scripts/download_datasets.sh."
                    )
            else:
                self.image_paths = self._glob_images(sharp_dir)
                self._blur_paths = self._glob_images(blur_dir)

                if len(self._blur_paths) != len(self.image_paths):
                    raise RuntimeError(
                        f"DeblurDataset: sharp/blur count mismatch "
                        f"({len(self.image_paths)} vs {len(self._blur_paths)})."
                    )

            # Append extra paired roots (e.g. RealBlur-R, RealBlur-J, HIDE)
            if self.split == "train":
                for extra in list(self.cfg.get("extra_roots", []) or []):
                    extra_path = Path(str(extra))
                    extra_sharp = extra_path / "sharp"
                    extra_blur = extra_path / "blur"
                    if extra_sharp.exists() and extra_blur.exists():
                        extra_sharp_imgs = self._glob_images(extra_sharp)
                        extra_blur_imgs = self._glob_images(extra_blur)
                        if len(extra_sharp_imgs) == len(extra_blur_imgs) and extra_sharp_imgs:
                            self.image_paths.extend(extra_sharp_imgs)
                            self._blur_paths.extend(extra_blur_imgs)
                    # silently skip missing/mismatched extra roots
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
