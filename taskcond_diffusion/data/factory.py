"""
taskcond_diffusion.data.factory
================================
Config-driven factories for building datasets and DataLoaders.

All construction is fully config-driven — no values are hardcoded.
The ``cfg`` argument must follow the schema defined in
``configs/base/dataset.yaml``.

Public API::

    from taskcond_diffusion.data.factory import build_dataset, build_dataloader

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.load("configs/base/dataset.yaml")
>>> ds = build_dataset(cfg, split="train")
>>> loader = build_dataloader(cfg, split="train")

References
----------
- PromptIR (Potlapalli et al., NeurIPS 2023): multi-task dataloader strategy.
  arXiv:2306.13090
- PyTorch DataLoader docs:
  https://pytorch.org/docs/stable/data.html
"""

from __future__ import annotations

from typing import Callable

import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from taskcond_diffusion.data.datasets.deblur import DeblurDataset
from taskcond_diffusion.data.datasets.denoise import DenoiseDataset
from taskcond_diffusion.data.datasets.lowlight import LowLightDataset
from taskcond_diffusion.data.datasets.superres import SuperResDataset
from taskcond_diffusion.data.datasets.universal import UniversalRestorationDataset

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SINGLE_TASK_REGISTRY: dict[str, type] = {
    "denoise":  DenoiseDataset,
    "deblur":   DeblurDataset,
    "superres": SuperResDataset,
    "lowlight": LowLightDataset,
}


def build_dataset(
    cfg: DictConfig,
    split: str = "train",
    virtual_length: int | None = None,
) -> Dataset:
    """Build a PyTorch ``Dataset`` from config.

    Constructs either a ``UniversalRestorationDataset`` (when
    ``cfg.dataset_type == "universal"`` or ``cfg.tasks`` contains more than
    one task) or a single-task dataset.

    Parameters
    ----------
    cfg : DictConfig
        Full dataset config node (from ``data`` section of experiment YAML).
        Required keys:

        - ``dataset_type`` : str, ``"universal"`` | ``"denoise"`` | ``"deblur"``
          | ``"superres"`` | ``"lowlight"`` (default ``"universal"``).
        - ``tasks``        : list[str], active tasks (universal mode only).
        - ``strategy``     : str, sampling strategy (universal mode only).
        - Per-task sub-nodes (e.g. ``cfg.denoise``, ``cfg.deblur``, …).

    split : str
        One of ``"train"`` | ``"val"`` | ``"test"``.
    virtual_length : int | None
        Override reported length (universal dataset only).

    Returns
    -------
    Dataset
        Constructed dataset instance.

    Raises
    ------
    ValueError
        If ``dataset_type`` is unknown.

    Example
    -------
    >>> cfg = OmegaConf.load("configs/base/dataset.yaml")
    >>> train_ds = build_dataset(cfg, split="train")
    >>> val_ds   = build_dataset(cfg, split="val")
    """
    dtype: str = str(cfg.get("dataset_type", "universal")).lower()

    if dtype == "universal":
        return UniversalRestorationDataset(
            cfg,
            split=split,
            virtual_length=virtual_length,
        )

    if dtype in _SINGLE_TASK_REGISTRY:
        task_cfg = cfg.get(dtype)
        if task_cfg is None:
            raise ValueError(
                f"build_dataset: config node '{dtype}' missing in dataset config."
            )
        return _SINGLE_TASK_REGISTRY[dtype](task_cfg, split=split)

    raise ValueError(
        f"Unknown dataset_type '{dtype}'. "
        f"Choose from: universal, {', '.join(_SINGLE_TASK_REGISTRY)}."
    )


def build_dataloader(
    cfg: DictConfig,
    split: str = "train",
    virtual_length: int | None = None,
    collate_fn: Callable | None = None,
    dataset: Dataset | None = None,
) -> DataLoader:
    """Build a PyTorch ``DataLoader`` from config.

    Reads ``cfg.loader`` sub-node for DataLoader hyperparameters
    (batch size, num_workers, pin_memory, persistent_workers, prefetch_factor).
    Falls back to safe defaults when keys are absent.

    Parameters
    ----------
    cfg : DictConfig
        Full dataset config node.  Must have a ``loader`` sub-node:

        - ``loader.batch_size``           : int  (default 8)
        - ``loader.num_workers``          : int  (default 4)
        - ``loader.pin_memory``           : bool (default True)
        - ``loader.persistent_workers``   : bool (default True when
          ``num_workers > 0``)
        - ``loader.prefetch_factor``      : int  (default 2)
        - ``loader.drop_last``            : bool (default True for train,
          False otherwise)

    split : str
        ``"train"`` | ``"val"`` | ``"test"``.
    virtual_length : int | None
        Forwarded to :func:`build_dataset` when ``dataset`` is None.
    collate_fn : Callable | None
        Custom collate function. Uses PyTorch default when ``None``.
    dataset : Dataset | None
        Pre-built dataset.  If provided, ``build_dataset`` is not called.

    Returns
    -------
    DataLoader

    Example
    -------
    >>> loader = build_dataloader(cfg, split="train")
    >>> batch = next(iter(loader))
    >>> batch["clean"].shape   # (B, C, H, W) in [-1, 1]
    """
    if dataset is None:
        dataset = build_dataset(cfg, split=split, virtual_length=virtual_length)

    loader_cfg: DictConfig = cfg.get("loader", {})
    batch_size: int = int(loader_cfg.get("batch_size", 8))
    num_workers: int = int(loader_cfg.get("num_workers", 4))
    pin_memory: bool = bool(loader_cfg.get("pin_memory", True))
    prefetch_factor: int | None = (
        int(loader_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None
    )
    persistent_workers: bool = bool(
        loader_cfg.get("persistent_workers", num_workers > 0)
    )
    drop_last: bool = bool(loader_cfg.get("drop_last", split == "train"))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and (num_workers > 0),
        prefetch_factor=prefetch_factor,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )
