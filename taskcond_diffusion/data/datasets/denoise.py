"""
taskcond_diffusion.data.datasets.denoise
==========================================
Denoising dataset: BSD68, SIDD, DND.

Applies synthetic noise on-the-fly (Gaussian, Poisson, S&P, JPEG) via
:class:`~taskcond_diffusion.data.degradations.pipeline.DegradationPipeline`.

For SIDD and DND, ground-truth / noisy pairs are loaded from disk.

References
----------
- BSD68: Berkeley Segmentation Dataset (Martin et al., ICCV 2001).
- SIDD: Smartphone Image Denoising Dataset (Abdelhamed et al., CVPR 2018).
- DND: Darmstadt Noise Dataset (Plotz & Roth, CVPR 2017).
- DnCNN: Zhang et al., IEEE TIP 2017. arXiv:1608.03981

Example
-------
>>> cfg = OmegaConf.create({"root": "datasets/denoise/BSD68",
...                          "split": "test", "patch_size": 128,
...                          "denoise": {"noise_type": "gaussian",
...                                       "sigma_min": 25, "sigma_max": 25}})
>>> ds = DenoiseDataset(cfg)
>>> sample = ds[0]   # {"clean": Tensor, "degraded": Tensor, "task_id": 0}
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig

from taskcond_diffusion.data.datasets.base import BaseRestorationDataset
from taskcond_diffusion.data.degradations.pipeline import DegradationPipeline


class DenoiseDataset(BaseRestorationDataset):
    """Denoising dataset supporting BSD68, SIDD, and DND.

    Parameters
    ----------
    cfg : DictConfig
        Must contain:

        - ``root``    : str, path containing clean ``.png`` images.
        - ``split``   : str, ``"train"`` | ``"val"`` | ``"test"``.
        - ``denoise`` : DictConfig, degradation sub-config
          (``noise_type``, ``sigma_min``, ``sigma_max``, …).

        Optional:

        - ``paired``  : bool, if True loads ``(clean, noisy)`` pairs from
          disk (SIDD/DND-style).  Expects ``clean/`` and ``noisy/``
          subfolders.  Default ``False``.
    """

    TASK_ID: int = 0

    def __init__(self, cfg: DictConfig, split: str | None = None) -> None:
        self.paired: bool = bool(cfg.get("paired", False))
        # Build degradation pipeline before calling super().__init__
        # which calls _setup()
        self._pipeline = DegradationPipeline.build(
            "denoise", cfg.get("degradation", cfg)
        )
        super().__init__(cfg, split)

    @property
    def task_id(self) -> int:
        return self.TASK_ID

    def _setup(self) -> None:
        """Populate ``self.image_paths`` with clean image file paths."""
        if self.paired:
            clean_dir = self.root / "clean"
        else:
            clean_dir = self.root

        if not clean_dir.exists():
            raise FileNotFoundError(
                f"DenoiseDataset: directory not found: {clean_dir}. "
                "Run scripts/download_datasets.sh to download BSD68/SIDD/DND."
            )

        self.image_paths = self._glob_images(clean_dir)

        if not self.image_paths:
            raise RuntimeError(
                f"DenoiseDataset: no images found in {clean_dir}."
            )

        # For paired datasets, store noisy paths separately
        if self.paired:
            noisy_dir = self.root / "noisy"
            self._noisy_paths = self._glob_images(noisy_dir)
            if len(self._noisy_paths) != len(self.image_paths):
                raise RuntimeError(
                    f"Paired denoising dataset mismatch: "
                    f"{len(self.image_paths)} clean vs "
                    f"{len(self._noisy_paths)} noisy images."
                )

    def _load_pair(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Load a clean/noisy pair at index ``idx``.

        If ``paired=True``, loads real noise pair from disk.
        Otherwise applies synthetic noise on-the-fly.

        Parameters
        ----------
        idx : int
            Sample index.

        Returns
        -------
        clean, degraded : torch.Tensor
            Shape ``(C, H, W)``, values in ``[0, 1]``.
        metadata : dict
            Degradation parameters.
        """
        clean = self._load_image(self.image_paths[idx])

        if self.paired:
            degraded = self._load_image(self._noisy_paths[idx])
            meta = {"noise_type": "real", "paired": True}
        else:
            degraded, meta = self._pipeline(clean)

        return clean, degraded, meta

    def __repr__(self) -> str:
        return (
            f"DenoiseDataset("
            f"split='{self.split}', "
            f"n={len(self)}, "
            f"paired={self.paired}, "
            f"root='{self.root}')"
        )
