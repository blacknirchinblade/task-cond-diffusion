"""
data.datasets.denoise
==========================================
Denoising dataset: BSD68, SIDD, DND.

Applies synthetic noise on-the-fly (Gaussian, Poisson, S&P, JPEG) via
:class:`~data.degradations.pipeline.DegradationPipeline`.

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

import logging
from pathlib import Path

import torch
from omegaconf import DictConfig

from data.datasets.base import BaseRestorationDataset
from data.degradations.pipeline import DegradationPipeline


logger = logging.getLogger(__name__)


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
    _IMAGE_EXTS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tiff", ".bmp")

    def __init__(self, cfg: DictConfig, split: str | None = None) -> None:
        self._task_id: int = int(cfg.get("task_id", self.TASK_ID))
        self.paired: bool = bool(cfg.get("paired", False))
        # Build degradation pipeline before calling super().__init__
        # which calls _setup()
        self._pipeline = DegradationPipeline.build(
            "denoise", cfg.get("degradation", cfg)
        )
        super().__init__(cfg, split)

    @property
    def task_id(self) -> int:
        return self._task_id

    def _setup(self) -> None:
        """Populate ``self.image_paths`` with clean image file paths.

        Supports ``extra_roots`` config key (list of additional directories)
        to augment training data (e.g. Flickr2K, WED, DIV2K train).
        Extra roots are silently skipped if the directory does not exist.
        """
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

        # SIDD sometimes appears as split directories (train/val/test) containing
        # both GT and NOISY images; only GT should be used as clean supervision.
        self.image_paths = self._maybe_filter_sidd_gt(clean_dir, self.image_paths)

        # For SIDD *_clean aliases, resolve symlink entries to their canonical
        # scene file targets while preserving split cardinality (e.g. val=40).
        resolved_alias_paths = self._resolve_sidd_alias_targets(clean_dir, self.image_paths)
        if resolved_alias_paths is not None:
            if len(resolved_alias_paths) != len(self.image_paths):
                logger.warning(
                    "DenoiseDataset: resolved %d/%d SIDD alias entries under %s.",
                    len(resolved_alias_paths),
                    len(self.image_paths),
                    clean_dir,
                )
            self.image_paths = resolved_alias_paths

        # If *_clean aliases are stale broken symlinks, auto-fallback to SIDD
        # scene folders and collect GT images directly.
        if not self.image_paths and not self.paired:
            fallback = self._resolve_sidd_clean_fallback(clean_dir)
            if fallback is not None:
                fallback_dir, fallback_paths = fallback
                logger.warning(
                    "DenoiseDataset: '%s' has no readable images. Falling back "
                    "to SIDD GT files in '%s' (%d images).",
                    clean_dir,
                    fallback_dir,
                    len(fallback_paths),
                )
                clean_dir = fallback_dir
                self.image_paths = fallback_paths

        if not self.image_paths:
            raise RuntimeError(
                f"DenoiseDataset: no readable images found in {clean_dir}. "
                "If this path contains symlinks, run scripts/repair_sidd_links.py."
            )

        # Append extra training roots (Flickr2K, WED, DIV2K, etc.)
        if self.split == "train":
            for extra in list(self.cfg.get("extra_roots", []) or []):
                extra_path = Path(str(extra))
                if extra_path.exists():
                    extra_imgs = self._glob_images(extra_path)
                    self.image_paths.extend(extra_imgs)
                # silently skip missing extra roots (not yet downloaded)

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

    @classmethod
    def _collect_sidd_gt_images(cls, split_dir: Path) -> list[Path]:
        """Collect clean GT images from a SIDD split directory.

        SIDD has two possible layouts:
        1. Scene subdirs with ``*_GT_SRGB_*.PNG`` files (standard SIDD archive layout).
        2. ``clean/`` subdir with direct clean images (post-extraction layout).

        Returns
        -------
        list[Path]
            Sorted list of clean/gt image paths.
        """
        # Priority 1: direct clean/ subdir
        clean_subdir = split_dir / "clean"
        if clean_subdir.exists():
            clean_imgs = []
            for ext in cls._IMAGE_EXTS:
                clean_imgs.extend(clean_subdir.rglob(f"*{ext}"))
                clean_imgs.extend(clean_subdir.rglob(f"*{ext.upper()}"))
            valid = []
            for p in clean_imgs:
                try:
                    if p.is_file() and p.stat().st_size > 0:
                        valid.append(p)
                except OSError:
                    pass
            if valid:
                return sorted(set(valid))

        # Priority 2: GT images in scene subdirs
        gt_images = []
        for ext in cls._IMAGE_EXTS:
            gt_images.extend(split_dir.rglob(f"*{ext}"))
            gt_images.extend(split_dir.rglob(f"*{ext.upper()}"))
        gt_images = [
            p for p in gt_images
            if "_GT_SRGB_" in p.name.upper() or "_GT_" in p.name.upper()
        ]
        valid = []
        for p in gt_images:
            try:
                if p.is_file() and p.stat().st_size > 0:
                    valid.append(p)
            except OSError:
                pass
        return sorted(set(valid))

    @classmethod
    def _resolve_sidd_alias_targets(
        cls,
        clean_dir: Path,
        paths: list[Path],
    ) -> list[Path] | None:
        """Resolve SIDD ``*_clean`` alias entries to real image targets."""
        if clean_dir.name.lower() not in {"train_clean", "val_clean", "test_clean"}:
            return None

        resolved: list[Path] = []
        for p in paths:
            try:
                target = p.resolve(strict=True)
            except FileNotFoundError:
                continue

            try:
                if target.is_file() and target.stat().st_size > 0 and target.suffix.lower() in cls._IMAGE_EXTS:
                    resolved.append(target)
            except OSError:
                pass

        return sorted(set(resolved))

    def _maybe_filter_sidd_gt(self, root_dir: Path, paths: list[Path]) -> list[Path]:
        """If ``root_dir`` is a SIDD split directory, keep only GT images."""
        if self.paired or not paths:
            return paths

        root_parts = {p.lower() for p in root_dir.parts}
        is_sidd_split = (
            "sidd" in root_parts
            and root_dir.name.lower() in {"train", "val", "test"}
        )
        if not is_sidd_split:
            return paths

        gt_paths = self._collect_sidd_gt_images(root_dir)
        if not gt_paths:
            return paths

        if len(gt_paths) != len(paths):
            logger.info(
                "DenoiseDataset: using %d GT images from %s (filtered from %d files).",
                len(gt_paths),
                root_dir,
                len(paths),
            )
        return gt_paths

    def _resolve_sidd_clean_fallback(
        self,
        clean_dir: Path,
    ) -> tuple[Path, list[Path]] | None:
        """Resolve fallback from broken ``*_clean`` aliases to SIDD scene dirs."""
        name = clean_dir.name.lower()
        split: str | None = None
        split_parent: Path | None = None

        if name in {"train_clean", "val_clean", "test_clean"}:
            split = name.replace("_clean", "")
            split_parent = clean_dir.parent
        elif name == "clean" and clean_dir.parent.name.lower() in {"train", "val", "test"}:
            split = clean_dir.parent.name.lower()
            split_parent = clean_dir.parent.parent

        if split is None or split_parent is None:
            return None

        split_dir = split_parent / split
        if not split_dir.exists():
            return None

        gt_paths = self._collect_sidd_gt_images(split_dir)
        if not gt_paths:
            return None
        return split_dir, gt_paths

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
