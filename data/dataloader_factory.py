"""Dataloader factory for creating train/val/test dataloaders from config.

Provides a single entry point for constructing PyTorch DataLoaders for
single-task or multi-task restoration training with optional distributed
data parallel support.

Uses the ``data.datasets`` package for all dataset
construction. Datasets return ``{"clean", "degraded", "task_id", "path",
"meta"}`` which is exactly what ``DiffusionTrainer`` expects.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, DistributedSampler

from data.datasets import (
    DeblurDataset,
    DenoiseDataset,
    LowLightDataset,
    SuperResDataset,
    UniversalRestorationDataset,
)

logger = logging.getLogger(__name__)


def _world_size_from_env() -> int:
    """Return world size from environment, defaulting to 1."""
    raw = os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1"))
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1


def _system_memory_gb() -> float | None:
    """Return total system RAM in GiB when available."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None

    if pages <= 0 or page_size <= 0:
        return None

    return float(pages * page_size) / (1024 ** 3)


def _restoration_collate(batch: list[dict]) -> dict:
    """Custom collate that stacks tensors and collects meta as a list.

    The default PyTorch collate fails when mixing tasks because the
    ``"meta"`` dicts have different keys per task. This collate stacks
    ``clean``, ``degraded``, ``task_id`` into tensors and keeps ``meta``
    and ``path`` as plain lists.
    """
    # Filter out None samples (from failed loads)
    batch = [s for s in batch if s is not None]
    if len(batch) == 0:
        raise RuntimeError("Empty batch after filtering failed samples")

    return {
        "clean": torch.stack([s["clean"] for s in batch]),
        "degraded": torch.stack([s["degraded"] for s in batch]),
        "task_id": torch.tensor([s["task_id"] for s in batch], dtype=torch.long),
        "path": [s.get("path", "") for s in batch],
        "meta": [s.get("meta", {}) for s in batch],
    }

_SINGLE_TASK_REGISTRY: dict[str, type] = {
    "denoise": DenoiseDataset,
    "deblur": DeblurDataset,
    "superres": SuperResDataset,
    "lowlight": LowLightDataset,
}

# Export for evaluate.py compatibility
DATASET_REGISTRY = _SINGLE_TASK_REGISTRY


def _task_cfg_with_task_id(ds_cfg: DictConfig, task_name: str) -> DictConfig | None:
    """Return task config with optional task_id injected from dataset.task_ids."""
    task_cfg = ds_cfg.get(task_name)
    if task_cfg is None:
        return None

    cfg = OmegaConf.create(OmegaConf.to_container(task_cfg, resolve=False))
    task_ids = ds_cfg.get("task_ids", {})
    if cfg.get("task_id") is None and task_ids is not None and task_name in task_ids:
        cfg.task_id = int(task_ids.get(task_name))

    aug_cfg = ds_cfg.get("augmentation", {})
    if cfg.get("patch_size") is None:
        cfg.patch_size = int(aug_cfg.get("random_crop_size", 256))
    if cfg.get("random_horizontal_flip") is None:
        cfg.random_horizontal_flip = bool(aug_cfg.get("random_horizontal_flip", True))
    if cfg.get("random_vertical_flip") is None:
        cfg.random_vertical_flip = bool(aug_cfg.get("random_vertical_flip", False))
    if cfg.get("normalize") is None:
        cfg.normalize = "minus1_1"
    return cfg


def _build_task_dataset(
    config: DictConfig,
    task_name: str,
    split: str,
) -> Optional[DenoiseDataset | DeblurDataset | SuperResDataset | LowLightDataset]:
    """Build a single-task dataset from config.

    Args:
        config: Full project configuration.
        task_name: Name of the task (denoise, deblur, superres, lowlight).
        split: Dataset split (train, val, test).

    Returns:
        Dataset instance or None if configuration is missing.
    """
    if task_name not in _SINGLE_TASK_REGISTRY:
        logger.warning("Unknown task '%s', skipping. Available: %s", task_name, list(_SINGLE_TASK_REGISTRY.keys()))
        return None

    ds_cfg = config.get("dataset", config)
    task_cfg = _task_cfg_with_task_id(ds_cfg, task_name)

    if task_cfg is None:
        logger.warning("No config for task '%s', skipping.", task_name)
        return None

    try:
        dataset = _SINGLE_TASK_REGISTRY[task_name](task_cfg, split=split)
        logger.info("Built %s dataset for '%s' split: %d samples", task_name, split, len(dataset))
        return dataset
    except FileNotFoundError as exc:
        logger.warning("Data not found for %s/%s: %s", task_name, split, exc)
        return None
    except (RuntimeError, ValueError) as exc:
        logger.error("Failed to build %s dataset for '%s' split: %s", task_name, split, exc)
        return None


def _get_optimal_workers() -> int:
    """Determine optimal number of dataloader workers.

    Heuristic:
    - Single-GPU: scale with CPU cores and available RAM, cap at 16.
    - Multi-GPU/DDP: distribute workers across processes, cap at 12.

    Returns:
        Recommended number of workers based on CPU count and GPU count.
    """
    cpu_count = os.cpu_count() or 4
    total_ram_gb = _system_memory_gb()
    world_size = _world_size_from_env()
    available = max(1, cpu_count - world_size)

    if world_size == 1:
        # Start from ~60% of CPU cores, then bump for high-RAM hosts that
        # can keep more workers and pinned pages without pressure.
        target = max(4, int(round(cpu_count * 0.6)))
        if total_ram_gb is not None:
            if total_ram_gb >= 48:
                target = max(target, 14)
            elif total_ram_gb >= 32:
                target = max(target, 12)

        return max(4, min(16, cpu_count - 2, target))

    workers_per_proc = max(4, available // world_size)
    return min(12, workers_per_proc)


def _build_universal_dataset_cfg(ds_cfg: DictConfig) -> DictConfig:
    """Build config for UniversalRestorationDataset with sampling aliases.

    UniversalRestorationDataset expects top-level keys ``strategy`` and
    ``weights`` while project configs currently store them under
    ``dataset.dataloader.task_sampling`` and ``dataset.dataloader.task_weights``.
    This adapter keeps backward compatibility with both layouts.
    """
    cfg = OmegaConf.create(OmegaConf.to_container(ds_cfg, resolve=False))
    dl_cfg = ds_cfg.get("dataloader", {})

    if cfg.get("strategy") is None:
        cfg.strategy = str(dl_cfg.get("task_sampling", "uniform"))

    if cfg.get("weights") is None:
        raw_weights = dl_cfg.get("task_weights", None)
        if raw_weights is not None:
            cfg.weights = list(raw_weights)

    if cfg.get("task_weighting") is None:
        tw_cfg = dl_cfg.get("task_weighting", None)
        if tw_cfg is not None:
            cfg.task_weighting = tw_cfg

    return cfg


def create_dataloaders(
    config: DictConfig,
    multitask: bool = True,
) -> dict[str, DataLoader]:
    """Create train, validation, and test dataloaders from config.

    When ``multitask`` is True, uses ``UniversalRestorationDataset`` to
    combine all enabled tasks. Otherwise builds a single-task dataset for
    the first (or only) task listed in ``config.dataset.tasks``.

    Args:
        config: Full project configuration (contains ``dataset`` and
            ``training`` sections).
        multitask: Whether to create a multi-task combined dataset.

    Returns:
        Dictionary with keys ``"train"``, ``"val"``, ``"test"`` (if data exists).

    Raises:
        RuntimeError: If no dataloaders could be created.
    """
    distributed = (
        config.training.distributed.get("enabled", False)
        or dist.is_initialized()
    )

    ds_cfg = config.dataset
    dl_cfg = ds_cfg.get("dataloader", {})

    batch_size: int = int(dl_cfg.get("batch_size", config.training.get("batch_size", 8)))
    num_workers: int = int(dl_cfg.get("num_workers", config.training.get("num_workers", _get_optimal_workers())))
    pin_memory: bool = bool(dl_cfg.get("pin_memory", config.training.get("pin_memory", True)))
    persistent: bool = bool(dl_cfg.get("persistent_workers", num_workers > 0))
    prefetch: int | None = int(dl_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None
    auto_tune_io: bool = bool(dl_cfg.get("auto_tune_io", True))

    if auto_tune_io:
        num_workers = max(0, min(num_workers, _get_optimal_workers()))

        if not torch.cuda.is_available():
            pin_memory = False

        if num_workers == 0:
            persistent = False
            prefetch = None
        else:
            prefetch = int(prefetch or 2)
            # Single-GPU can usually benefit from slightly deeper prefetching.
            if _world_size_from_env() == 1:
                prefetch = max(prefetch, 3)

    logger.info(
        "DataLoader config: batch_size=%d, num_workers=%d, pin_memory=%s, "
        "prefetch_factor=%s, persistent_workers=%s, auto_tune_io=%s",
        batch_size,
        num_workers,
        pin_memory,
        prefetch,
        persistent and (num_workers > 0),
        auto_tune_io,
    )

    loaders: dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        try:
            if multitask:
                dataset = UniversalRestorationDataset(
                    _build_universal_dataset_cfg(ds_cfg),
                    split=split,
                )
            else:
                tasks = list(ds_cfg.get("tasks", []))
                task = tasks[0] if tasks else "denoise"
                task_cfg = _task_cfg_with_task_id(ds_cfg, task)
                if task_cfg is None:
                    logger.warning("No config node for task '%s', skipping split '%s'.", task, split)
                    continue
                dataset = _SINGLE_TASK_REGISTRY[task](task_cfg, split=split)
        except FileNotFoundError as exc:
            logger.warning("Skipping %s split (data not found): %s", split, exc)
            continue
        except (RuntimeError, ValueError) as exc:
            logger.error("Error creating %s dataset: %s", split, exc)
            continue

        if len(dataset) == 0:
            logger.warning("Empty dataset for split '%s', skipping.", split)
            continue

        sampler = None
        shuffle = (split == "train")
        if distributed:
            sampler = DistributedSampler(dataset, shuffle=shuffle)
            shuffle = False

        try:
            loaders[split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                sampler=sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent and (num_workers > 0),
                prefetch_factor=prefetch,
                drop_last=(split == "train"),
                collate_fn=_restoration_collate,
            )

            logger.info(
                "Created %s dataloader: %d samples, batch_size=%d, distributed=%s",
                split,
                len(dataset),
                batch_size,
                distributed,
            )
        except Exception as exc:
            logger.error("Failed to create %s DataLoader: %s", split, exc)
            continue

    if not loaders:
        raise RuntimeError("No dataloaders created. Check data paths and configuration.")

    return loaders


def create_single_task_dataloader(
    config: DictConfig,
    task_name: str,
    split: str = "val",
    batch_size: Optional[int] = None,
) -> Optional[DataLoader]:
    """Create a dataloader for a single task and split.

    Convenience function for evaluation scripts that need a single-task loader.

    Args:
        config: Full project configuration.
        task_name: Task name (denoise, deblur, superres, lowlight).
        split: Dataset split (train, val, test).
        batch_size: Override batch size (uses config default if None).

    Returns:
        DataLoader or None if dataset creation fails.
    """
    dataset = _build_task_dataset(config, task_name, split)
    if dataset is None:
        return None

    ds_cfg = config.get("dataset", config)
    dl_cfg = ds_cfg.get("dataloader", {})

    if batch_size is None:
        batch_size = int(dl_cfg.get("batch_size", 8))

    num_workers = int(dl_cfg.get("num_workers", _get_optimal_workers()))
    pin_memory = bool(dl_cfg.get("pin_memory", True))
    persistent = bool(dl_cfg.get("persistent_workers", num_workers > 0))
    prefetch = int(dl_cfg.get("prefetch_factor", 2)) if num_workers > 0 else None
    auto_tune_io = bool(dl_cfg.get("auto_tune_io", True))

    if auto_tune_io:
        num_workers = max(0, min(num_workers, _get_optimal_workers()))
        if not torch.cuda.is_available():
            pin_memory = False

        if num_workers == 0:
            persistent = False
            prefetch = None
        else:
            prefetch = int(prefetch or 2)
            if _world_size_from_env() == 1:
                prefetch = max(prefetch, 3)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch,
        persistent_workers=persistent and (num_workers > 0),
        collate_fn=_restoration_collate,
    )
