"""
taskcond_diffusion.training.collate
======================================
Custom DataLoader collate function for heterogeneous restoration batches.

The UniversalRestorationDataset samples from multiple tasks within a
single batch.  Each task returns a different set of ``meta`` keys
(e.g. deblur adds ``kernel_size``; denoise adds ``sigma``).
PyTorch's default collate raises ``KeyError`` on such batches.

This module provides ``restoration_collate`` which:

1. Stacks ``input`` and ``target`` tensors normally.
2. Stacks ``task_id`` tensors normally.
3. Merges per-sample ``meta`` dicts with ``None`` padding for missing
   keys — downstream code can detect and filter ``None`` values.

Public API::

    from taskcond_diffusion.training.collate import restoration_collate

Example
-------
>>> loader = DataLoader(dataset, batch_size=8, collate_fn=restoration_collate)
"""

from __future__ import annotations

from typing import Any

import torch


def restoration_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate a list of restoration sample dicts into a batch dict.

    Handles heterogeneous ``meta`` sub-dicts by collecting all keys
    present in any sample and padding missing per-sample values with
    ``None``.

    Parameters
    ----------
    batch : list[dict]
        List of sample dicts, each containing at minimum:
        ``"input"`` (Tensor), ``"target"`` (Tensor), ``"task_id"`` (int),
        and ``"meta"`` (dict).

    Returns
    -------
    dict
        Batch dict with:
        - ``"input"``   : ``(B, C, H, W)`` stacked tensor
        - ``"target"``  : ``(B, C, H, W)`` stacked tensor
        - ``"task_id"`` : ``(B,)`` long tensor
        - ``"meta"``    : dict mapping key → list of B values (``None`` if absent)
    """
    inputs   = torch.stack([s["degraded"] for s in batch], dim=0)
    targets  = torch.stack([s["clean"]    for s in batch], dim=0)
    task_ids = torch.tensor([s["task_id"] for s in batch], dtype=torch.long)

    # Collect all meta keys across the batch
    all_meta_keys: set[str] = set()
    for s in batch:
        all_meta_keys.update(s.get("meta", {}).keys())

    meta: dict[str, list[Any]] = {key: [] for key in sorted(all_meta_keys)}
    for s in batch:
        sample_meta = s.get("meta", {})
        for key in meta:
            meta[key].append(sample_meta.get(key, None))

    return {
        "input":   inputs,
        "target":  targets,
        "task_id": task_ids,
        "meta":    meta,
    }
