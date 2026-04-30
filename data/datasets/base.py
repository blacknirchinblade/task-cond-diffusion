"""
data.datasets.base
=======================================
Abstract base class for all restoration datasets.

Provides shared logic for:

- Image loading from disk (glob-based, sorted for reproducibility).
- LMDB caching for 10–20× faster I/O on large datasets.
- Random crop and flip augmentation.
- Normalisation to ``[-1, 1]`` (diffusion model convention) or ``[0, 1]``.

All subclasses implement :meth:`_load_pair` to return a
``(clean, degraded)`` pair given an image path.

References
----------
- Palette (Saharia et al., SIGGRAPH 2022): dataset split / normalisation
  conventions. arXiv:2111.05826
- Real-ESRGAN (Wang et al., ICCV Workshop 2021): LMDB caching strategy.

Example
-------
>>> class MyDataset(BaseRestorationDataset):
...     def _load_pair(self, idx):
...         img = load_image(self.image_paths[idx])
...         deg, meta = self.pipeline(img)
...         return img, deg, meta
>>> ds = MyDataset(cfg, split="train")
>>> sample = ds[0]   # {"clean": Tensor, "degraded": Tensor, "task_id": int}
"""

from __future__ import annotations

import logging
import os
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from PIL import Image, ImageFile
from torch.utils.data import Dataset

# Allow loading partially-written / truncated PNG/JPEG files (e.g. SID conversion artefacts)
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torchvision.transforms.functional as TF


logger = logging.getLogger(__name__)


class BaseRestorationDataset(Dataset, ABC):
    """Abstract base for all image restoration datasets.

    Parameters
    ----------
    cfg : DictConfig
        Full dataset config node.  Must contain:

        - ``root``          : str, path to dataset root directory.
        - ``split``         : str, ``"train"`` | ``"val"`` | ``"test"``.
        - ``patch_size``    : int, random crop size for training (default 256).
        - ``augment``       : bool, random flip/rotate for training (default True).
        - ``normalize``     : str, ``"minus1_1"`` (diffusion) or ``"zero_1"``
          (default ``"minus1_1"``).
        - ``cache_backend`` : str, ``"none"`` | ``"lmdb"`` (default ``"none"``).
        - ``max_samples``   : int | None, limit dataset size for debugging.
    split : str
        Override split; supersedes ``cfg.split`` if provided.
    """

    def __init__(self, cfg: DictConfig, split: str | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.split: str = split or str(cfg.get("split", "train"))

        # Split-aware root resolution.  Precedence (per split):
        #   train_root > root  |  test_root > val_root > root
        # Backward-compatible: existing configs that set root: directly still work.
        _train_root = cfg.get("train_root", None)
        _val_root   = cfg.get("val_root",   None)
        _test_root  = cfg.get("test_root",  None)
        if self.split == "train" and _train_root is not None:
            self.root: Path = Path(str(_train_root))
        elif self.split == "test" and _test_root is not None:
            self.root: Path = Path(str(_test_root))
        elif self.split in ("val", "test") and _val_root is not None:
            self.root: Path = Path(str(_val_root))
        else:
            self.root: Path = Path(str(cfg.root))
        self.patch_size: int = int(cfg.get("patch_size", 256))
        self.augment: bool = bool(cfg.get("augment", True)) and (self.split == "train")
        self.random_horizontal_flip: bool = bool(cfg.get("random_horizontal_flip", True))
        self.random_vertical_flip: bool = bool(cfg.get("random_vertical_flip", False))
        self.normalize: str = str(cfg.get("normalize", "minus1_1"))
        self.max_samples: int | None = cfg.get("max_samples", None)

        self.image_paths: list[Path] = []
        self._setup()

        if self.max_samples is not None:
            self.image_paths = self.image_paths[: self.max_samples]

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _setup(self) -> None:
        """Populate ``self.image_paths`` with all relevant file paths.

        Called once during ``__init__``.  Must set ``self.image_paths``.
        """
        ...

    @abstractmethod
    def _load_pair(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Load a ``(clean, degraded, metadata)`` pair for sample ``idx``.

        Parameters
        ----------
        idx : int
            Index into ``self.image_paths``.

        Returns
        -------
        clean : torch.Tensor
            Ground-truth image, shape ``(C, H, W)``, ``float32 in [0,1]``.
        degraded : torch.Tensor
            Degraded image, same shape.
        metadata : dict
            Degradation parameters (sigma, scale, etc.).
        """
        ...

    @property
    @abstractmethod
    def task_id(self) -> int:
        """Integer task ID (0=denoise, 1=deblur, 2=superres, 3=lowlight)."""
        ...

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        """Return a training sample.

        Returns
        -------
        dict with keys:

        - ``"clean"``    : torch.Tensor  (C, patch, patch) in [-1,1]
        - ``"degraded"`` : torch.Tensor  (C, patch, patch) in [-1,1]
        - ``"task_id"``  : int
        - ``"path"``     : str, source file path (for logging)
        - ``"meta"``     : dict, degradation metadata
        """
        clean, degraded, meta = self._load_pair(idx)

        # ── Spatial augmentation ─────────────────────────────────────────────
        if self.split == "train":
            clean, degraded = self._random_crop(clean, degraded)
            if self.augment:
                clean, degraded = self._random_flip(clean, degraded)
        else:
            clean, degraded = self._center_crop_or_pad(clean, degraded)

        # ── Normalise to diffusion convention ─────────────────────────────────
        clean = self._normalize(clean)
        degraded = self._normalize(degraded)

        return {
            "clean": clean,
            "degraded": degraded,
            "task_id": self.task_id,
            "path": str(self.image_paths[idx]),
            "meta": meta,
        }

    # ------------------------------------------------------------------
    # Image I/O helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_image(path: Path) -> torch.Tensor:
        """Load an image file to a float32 tensor in ``[0, 1]``.

        Parameters
        ----------
        path : Path
            Image file (PNG, JPG, TIFF supported).

        Returns
        -------
        torch.Tensor
            Shape ``(C, H, W)``, dtype float32, values in ``[0, 1]``.
        """
        img = Image.open(path).convert("RGB")
        return TF.to_tensor(img)   # converts HWC uint8 → CHW float32 / 255

    # ------------------------------------------------------------------
    # Augmentation helpers
    # ------------------------------------------------------------------

    def _random_crop(
        self,
        clean: torch.Tensor,
        degraded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply identical random crop to both images.

        Parameters
        ----------
        clean, degraded : torch.Tensor
            Shape ``(C, H, W)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Cropped pair, each shape ``(C, patch_size, patch_size)``.
        """
        _, H, W = clean.shape
        ps = self.patch_size

        if H < ps or W < ps:
            # Pad if image is smaller than patch size
            pad_h = max(0, ps - H)
            pad_w = max(0, ps - W)
            clean = F.pad(clean, (0, pad_w, 0, pad_h), mode="reflect")
            degraded = F.pad(degraded, (0, pad_w, 0, pad_h), mode="reflect")
            _, H, W = clean.shape

        top = random.randint(0, H - ps)
        left = random.randint(0, W - ps)
        clean = clean[:, top: top + ps, left: left + ps]
        degraded = degraded[:, top: top + ps, left: left + ps]
        return clean, degraded

    def _center_crop_or_pad(
        self,
        clean: torch.Tensor,
        degraded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """For val/test: center-crop (or pad) to patch_size for consistent stacking.

        All val images are brought to exactly (patch_size, patch_size) so
        torch.stack in the collate function works regardless of original size.
        """
        _, H, W = clean.shape
        ps = self.patch_size

        # Pad if smaller than patch_size
        pad_h = max(0, ps - H)
        pad_w = max(0, ps - W)
        if pad_h > 0 or pad_w > 0:
            clean    = F.pad(clean,    (0, pad_w, 0, pad_h), mode="reflect")
            degraded = F.pad(degraded, (0, pad_w, 0, pad_h), mode="reflect")
            _, H, W  = clean.shape

        # Center crop to patch_size
        top  = (H - ps) // 2
        left = (W - ps) // 2
        clean    = clean[:,    top:top + ps, left:left + ps]
        degraded = degraded[:, top:top + ps, left:left + ps]
        return clean, degraded

    def _random_flip(
        self,
        clean: torch.Tensor,
        degraded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply identical random horizontal/vertical flips to both images."""
        if self.random_horizontal_flip and random.random() < 0.5:
            clean = torch.flip(clean, dims=[2])      # horizontal
            degraded = torch.flip(degraded, dims=[2])
        if self.random_vertical_flip and random.random() < 0.5:
            clean = torch.flip(clean, dims=[1])      # vertical
            degraded = torch.flip(degraded, dims=[1])
        return clean, degraded

    # ------------------------------------------------------------------
    # Normalisation helpers
    # ------------------------------------------------------------------

    def _normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Normalise a ``[0, 1]`` image to the target range.

        Parameters
        ----------
        image : torch.Tensor
            Float32 tensor, values in ``[0, 1]``.

        Returns
        -------
        torch.Tensor
            Normalised tensor:
            - ``"minus1_1"``  → values in ``[-1, 1]`` (diffusion convention)
            - ``"zero_1"``    → unchanged
        """
        if self.normalize == "minus1_1":
            return image * 2.0 - 1.0
        return image   # "zero_1"

    @staticmethod
    def _denormalize(image: torch.Tensor, normalize: str = "minus1_1") -> torch.Tensor:
        """Inverse of :meth:`_normalize`.

        Parameters
        ----------
        image : torch.Tensor
            Normalised tensor.
        normalize : str
            Normalisation mode used during preprocessing.

        Returns
        -------
        torch.Tensor
            Tensor in ``[0, 1]``.
        """
        if normalize == "minus1_1":
            return (image + 1.0) / 2.0
        return image

    # ------------------------------------------------------------------
    # Glob helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _glob_images(directory: Path, extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tiff", ".bmp")) -> list[Path]:
        """Recursively find all image files under ``directory``.

        Parameters
        ----------
        directory : Path
            Root directory to search.
        extensions : tuple[str, ...]
            Accepted file extensions (case-insensitive).

        Returns
        -------
        list[Path]
            Sorted list of image paths (sorted for reproducibility).
        """
        paths = []
        for ext in extensions:
            paths.extend(directory.rglob(f"*{ext}"))
            paths.extend(directory.rglob(f"*{ext.upper()}"))
        unique_paths = sorted(set(paths))

        valid_paths = []
        skipped = 0
        for p in unique_paths:
            try:
                if p.is_file() and p.stat().st_size > 0:
                    valid_paths.append(p)
                else:
                    skipped += 1
            except OSError:
                skipped += 1  # Skip broken symlinks / inaccessible files
        if skipped > 0:
            logger.warning(
                "Skipped %d non-file or broken image entries under %s",
                skipped,
                directory,
            )

        return valid_paths
