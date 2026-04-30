"""
data.datasets.lowlight
===========================================
Low-light enhancement dataset: LOL v1/v2, SID (Sony/Fuji), VE-LOL.

Supports both:

- **Real pairs**: normal/low-exposure pairs loaded from disk (LOL, SID).
- **Synthetic**: synthetic gamma + exposure degradation applied to clean
  images for cross-task data augmentation.

References
----------
- LOL: "Deep Retinex Decomposition for Low-Light Enhancement",
  Wei et al., BMVC 2018. (paired real low-light)
- SID: "Learning to See in the Dark", Chen et al., CVPR 2018.
- LOL v2: Yang et al., TPAMI 2021.

Expected directory structure (real paired)::

    LOL/
      train/
        low/   *.png
        high/  *.png
      eval15/
        low/   *.png
        high/  *.png

Example
-------
>>> cfg = OmegaConf.create({"root": "datasets/lowlight/LOL",
...                          "split": "train", "lowlight_type": "real"})
>>> ds = LowLightDataset(cfg)
>>> sample = ds[0]  # {"clean": Tensor, "degraded": Tensor, "task_id": 3}
"""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig

from data.datasets.base import BaseRestorationDataset
from data.degradations.pipeline import DegradationPipeline


class LowLightDataset(BaseRestorationDataset):
    """Low-light enhancement dataset for LOL, SID, and VE-LOL.

    Parameters
    ----------
    cfg : DictConfig
        Must contain:

        - ``root``           : str, primary dataset root (LOL structure:
          ``root/train/high``, ``root/train/low``, ``root/eval15/...``).
        - ``split``          : str, ``"train"`` | ``"val"`` | ``"test"``.
        - ``lowlight_type``  : str, ``"real"`` (paired from disk) |
          ``"synthetic"`` (on-the-fly gamma degradation).
        - ``high_dir``       : str, subfolder for normal-exposure images
          (default ``"high"``). Used when ``lowlight_type="real"``.
        - ``low_dir``        : str, subfolder for low-exposure images
          (default ``"low"``).  Used when ``lowlight_type="real"``.
        - ``extra_roots``    : list[str], optional additional dataset roots
          for training (e.g. SID).  Each must follow the same
          ``root/train/high`` + ``root/train/low`` structure.
          Missing or unconverted extras are silently skipped.
          Only used for ``split="train"``.
    """

    TASK_ID: int = 3

    def __init__(self, cfg: DictConfig, split: str | None = None) -> None:
        self._task_id: int = int(cfg.get("task_id", self.TASK_ID))
        self.lowlight_type: str = str(cfg.get("lowlight_type", "real"))
        self._pipeline = DegradationPipeline.build(
            "lowlight", cfg.get("degradation", cfg)
        )
        super().__init__(cfg, split)

    @property
    def task_id(self) -> int:
        return self._task_id

    def _setup(self) -> None:
        """Build image_paths list based on lowlight_type."""
        if self.lowlight_type == "real":
            # LOL structure: root/train/high/ and root/train/low/
            # or root/eval15/high/ and root/eval15/low/
            split_map = {"train": "train", "val": "val", "test": "eval15"}
            split_folder = split_map.get(self.split, self.split)

            high_dir_name: str = str(self.cfg.get("high_dir", "high"))
            low_dir_name: str  = str(self.cfg.get("low_dir",  "low"))

            high_dir = self.root / split_folder / high_dir_name
            low_dir  = self.root / split_folder / low_dir_name

            if not high_dir.exists():
                raise FileNotFoundError(
                    f"LowLightDataset: high dir not found: {high_dir}. "
                    "Download LOL from scripts/download_datasets.sh."
                )

            self.image_paths = self._glob_images(high_dir)
            self._low_paths  = self._glob_images(low_dir)

            if not self.image_paths:
                raise RuntimeError(
                    f"LowLightDataset: no images in {high_dir}."
                )

            # Extra training roots (e.g. SID converted by scripts/prepare_sid.py).
            # Only merged for training; val/test always use the primary root only.
            # Extras that haven't been converted yet are silently skipped.
            if self.split == "train":
                extra_roots = list(self.cfg.get("extra_roots", []) or [])
                for extra_root_str in extra_roots:
                    e_root  = Path(str(extra_root_str))
                    e_high  = e_root / "train" / high_dir_name
                    e_low   = e_root / "train" / low_dir_name
                    if not e_high.exists() or not e_low.exists():
                        # Not yet converted — skip without crashing
                        continue
                    extra_hi = self._glob_images(e_high)
                    extra_lo = self._glob_images(e_low)
                    if extra_hi and len(extra_hi) == len(extra_lo):
                        self.image_paths += extra_hi
                        self._low_paths  += extra_lo

            # Extra test roots (LOLv2, VE-LOL-L, LSRW, MIT, SID test splits).
            # Each extra root must have {root}/test/{high_dir} + {root}/test/{low_dir}.
            if self.split == "test":
                extra_test_roots = list(self.cfg.get("extra_test_roots", []) or [])
                for extra_root_str in extra_test_roots:
                    e_root = Path(str(extra_root_str))
                    e_high = e_root / "test" / high_dir_name
                    e_low  = e_root / "test" / low_dir_name
                    if not e_high.exists() or not e_low.exists():
                        continue
                    extra_hi = self._glob_images(e_high)
                    extra_lo = self._glob_images(e_low)
                    if extra_hi and len(extra_hi) == len(extra_lo):
                        self.image_paths += extra_hi
                        self._low_paths  += extra_lo

        else:
            # Synthetic mode: load any images as "clean"
            if not self.root.exists():
                raise FileNotFoundError(
                    f"LowLightDataset: root not found: {self.root}"
                )
            self.image_paths = self._glob_images(self.root)
            self._low_paths = None

    def _load_pair(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Load a normal/dark pair at index ``idx``."""
        clean = self._load_image(self.image_paths[idx])

        if self.lowlight_type == "real":
            degraded = self._load_image(self._low_paths[idx])
            meta = {"lowlight_type": "real_paired"}
        else:
            degraded, meta = self._pipeline(clean)

        return clean, degraded, meta

    def __repr__(self) -> str:
        return (
            f"LowLightDataset("
            f"split='{self.split}', "
            f"n={len(self)}, "
            f"lowlight_type='{self.lowlight_type}', "
            f"root='{self.root}')"
        )
