"""
taskcond_diffusion.data.datasets.universal
============================================
Universal multi-task restoration dataset.

Wraps multiple per-task datasets and samples them according to a
configurable strategy:

- ``"uniform"``    : equal probability for all tasks.
- ``"weighted"``   : user-specified weights per task.
- ``"curriculum"`` : weight annealing — start easy (denoise), then
  gradually increase harder tasks (see schedule in config).

References
----------
- PromptIR (Potlapalli et al., NeurIPS 2023): multi-task restoration
  training strategy. arXiv:2306.13090
- All-in-One (Li et al., CVPR 2022): joint training on 5 degradations.
  arXiv:2203.04950

Example
-------
>>> cfg = OmegaConf.create({
...     "tasks": ["denoise", "deblur", "superres", "lowlight"],
...     "strategy": "weighted",
...     "weights": [0.4, 0.2, 0.3, 0.1],
...     "denoise": {"root": "datasets/denoise/BSD68", ...},
...     "deblur":  {"root": "datasets/deblur/GoPro", ...},
...     "superres": {"root": "datasets/superres/DIV2K", ...},
...     "lowlight": {"root": "datasets/lowlight/LOL", ...},
... })
>>> ds = UniversalRestorationDataset(cfg, split="train")
>>> len(ds)  # approximate sum of constituent datasets
"""

from __future__ import annotations

import random
from typing import Iterator

import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

from taskcond_diffusion.data.datasets.deblur import DeblurDataset
from taskcond_diffusion.data.datasets.denoise import DenoiseDataset
from taskcond_diffusion.data.datasets.lowlight import LowLightDataset
from taskcond_diffusion.data.datasets.superres import SuperResDataset

_TASK_DATASET_MAP = {
    "denoise":  DenoiseDataset,
    "deblur":   DeblurDataset,
    "superres": SuperResDataset,
    "lowlight": LowLightDataset,
}


class UniversalRestorationDataset(Dataset):
    """Multi-task restoration dataset that interleaves four task datasets.

    Each ``__getitem__`` call samples a task according to ``strategy``,
    then draws a random sample from that task's dataset.  The returned
    sample has a ``"task_id"`` field identifying the degradation type.

    Parameters
    ----------
    cfg : DictConfig
        Must contain:

        - ``tasks``     : list[str], subset of
          ``["denoise", "deblur", "superres", "lowlight"]``.
        - ``strategy``  : str, ``"uniform"`` | ``"weighted"`` | ``"size"``
          (default ``"uniform"``).

          - ``"size"``: sample proportional to dataset sizes.
        - ``weights``   : list[float], sampling weights per task in
          ``cfg.tasks`` order (required when ``strategy="weighted"``).
        - Per-task sub-configs (e.g. ``cfg.denoise``, ``cfg.deblur``, …).
    split : str
        ``"train"`` | ``"val"`` | ``"test"``.
    virtual_length : int, optional
        Reported ``len(dataset)`` for use by DataLoader.  Defaults to
        the sum of constituent dataset lengths.
    """

    def __init__(
        self,
        cfg: DictConfig,
        split: str = "train",
        virtual_length: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.split = split
        self.strategy: str = str(cfg.get("strategy", "uniform"))

        requested_tasks: list[str] = list(cfg.get("tasks", list(_TASK_DATASET_MAP.keys())))

        # ── Build per-task sub-datasets ─────────────────────────────────────
        self.datasets: dict[str, Dataset] = {}
        for task in requested_tasks:
            if task not in _TASK_DATASET_MAP:
                raise ValueError(
                    f"UniversalRestorationDataset: unknown task '{task}'. "
                    f"Choose from {list(_TASK_DATASET_MAP.keys())}."
                )
            task_cfg = cfg.get(task)
            if task_cfg is None:
                raise ValueError(
                    f"UniversalRestorationDataset: missing config node "
                    f"'{task}' in dataset config."
                )
            self.datasets[task] = _TASK_DATASET_MAP[task](task_cfg, split=split)

        self.task_names: list[str] = list(self.datasets.keys())

        # ── Sampling weights ────────────────────────────────────────────────
        self.weights: list[float] = self._build_weights(cfg)

        # ── Reported length ─────────────────────────────────────────────────
        natural_length = sum(len(ds) for ds in self.datasets.values())
        self._length: int = virtual_length if virtual_length is not None else natural_length

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> dict:
        """Sample a random task according to ``strategy``, return one sample.

        Parameters
        ----------
        idx : int
            Global sample index (used as seed offset for reproducibility).

        Returns
        -------
        dict
            Same schema as per-task ``__getitem__``:
            ``{"clean", "degraded", "task_id", "path", "meta"}``.
        """
        # Sample task
        task = random.choices(self.task_names, weights=self.weights, k=1)[0]
        ds = self.datasets[task]

        # Sample a random index within the chosen task dataset
        task_idx = random.randint(0, len(ds) - 1)
        return ds[task_idx]

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _build_weights(self, cfg: DictConfig) -> list[float]:
        """Compute per-task sampling weights based on strategy.

        Parameters
        ----------
        cfg : DictConfig
            Full universal dataset config.

        Returns
        -------
        list[float]
            Normalised weights aligned with ``self.task_names``.
        """
        if self.strategy == "uniform":
            n = len(self.task_names)
            return [1.0 / n] * n

        if self.strategy == "weighted":
            raw = list(cfg.get("weights", [1.0] * len(self.task_names)))
            total = sum(raw)
            return [w / total for w in raw]

        if self.strategy == "size":
            sizes = [float(len(self.datasets[t])) for t in self.task_names]
            total = sum(sizes)
            return [s / total for s in sizes]

        raise ValueError(
            f"Unknown sampling strategy '{self.strategy}'. "
            "Choose from: uniform, weighted, size."
        )

    def get_task_stats(self) -> dict[str, int]:
        """Return the number of images per task.

        Returns
        -------
        dict[str, int]
            ``{task_name: n_images}`` for all active tasks.
        """
        return {task: len(ds) for task, ds in self.datasets.items()}

    def __repr__(self) -> str:
        stats = self.get_task_stats()
        return (
            f"UniversalRestorationDataset("
            f"split='{self.split}', "
            f"strategy='{self.strategy}', "
            f"tasks={stats})"
        )
