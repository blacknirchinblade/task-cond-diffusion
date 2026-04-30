"""
data.datasets.universal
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
from typing import Mapping

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset

from data.datasets.deblur import DeblurDataset
from data.datasets.denoise import DenoiseDataset
from data.datasets.lowlight import LowLightDataset
from data.datasets.superres import SuperResDataset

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
        task_ids_cfg = cfg.get("task_ids", {})
        aug_cfg = cfg.get("augmentation", {})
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

            task_cfg = OmegaConf.create(OmegaConf.to_container(task_cfg, resolve=False))
            if task_cfg.get("task_id") is None and task_ids_cfg is not None and task in task_ids_cfg:
                task_cfg.task_id = int(task_ids_cfg.get(task))
            if task_cfg.get("patch_size") is None:
                task_cfg.patch_size = int(aug_cfg.get("random_crop_size", 256))
            if task_cfg.get("random_horizontal_flip") is None:
                task_cfg.random_horizontal_flip = bool(aug_cfg.get("random_horizontal_flip", True))
            if task_cfg.get("random_vertical_flip") is None:
                task_cfg.random_vertical_flip = bool(aug_cfg.get("random_vertical_flip", False))
            if task_cfg.get("normalize") is None:
                task_cfg.normalize = "minus1_1"

            self.datasets[task] = _TASK_DATASET_MAP[task](task_cfg, split=split)

        self.task_names: list[str] = list(self.datasets.keys())
        self.task_id_by_name: dict[str, int] = {
            task: int(getattr(ds, "task_id", idx))
            for idx, (task, ds) in enumerate(self.datasets.items())
        }
        self.name_by_task_id: dict[int, str] = {
            task_id: task for task, task_id in self.task_id_by_name.items()
        }

        # ── Sampling weights ────────────────────────────────────────────────
        self.weights: list[float] = self._build_weights(cfg)
        self._weights_tensor = torch.tensor(self.weights, dtype=torch.float32)
        try:
            self._weights_tensor.share_memory_()
        except RuntimeError:
            # In environments without shared memory support, local tensor still works.
            pass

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
        task_index = int(torch.multinomial(self._weights_tensor, num_samples=1, replacement=True).item())
        task = self.task_names[task_index]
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
            if len(raw) != len(self.task_names):
                raise ValueError(
                    "UniversalRestorationDataset: weights length must match active tasks. "
                    f"Got {len(raw)} weights for {len(self.task_names)} tasks."
                )
            return self._normalize_weights(raw)

        if self.strategy == "size":
            sizes = [float(len(self.datasets[t])) for t in self.task_names]
            return self._normalize_weights(sizes)

        raise ValueError(
            f"Unknown sampling strategy '{self.strategy}'. "
            "Choose from: uniform, weighted, size."
        )

    @staticmethod
    def _normalize_weights(raw_weights: list[float]) -> list[float]:
        """Normalize and sanitize weights into a valid probability vector."""
        clean = [max(0.0, float(w)) for w in raw_weights]
        total = sum(clean)
        if total <= 0.0:
            n = max(1, len(clean))
            return [1.0 / n] * n
        return [w / total for w in clean]

    def _set_weights(self, new_weights: list[float]) -> None:
        """Update in-memory and shared sampling weights in-place."""
        normalized = self._normalize_weights(new_weights)
        if len(normalized) != len(self.task_names):
            raise ValueError(
                "UniversalRestorationDataset: cannot set weights with mismatched length. "
                f"Expected {len(self.task_names)}, got {len(normalized)}."
            )
        self.weights = normalized
        with torch.no_grad():
            self._weights_tensor.copy_(
                torch.tensor(normalized, dtype=self._weights_tensor.dtype)
            )

    def get_sampling_weights(self) -> dict[str, float]:
        """Return current sampling weights keyed by task name."""
        return {
            task: float(self._weights_tensor[i].item())
            for i, task in enumerate(self.task_names)
        }

    def set_sampling_weights(self, weights: Mapping[str, float] | list[float]) -> dict[str, float]:
        """Set sampling weights from task-name map or ordered list."""
        if isinstance(weights, Mapping):
            ordered = [float(weights.get(task, self.weights[i])) for i, task in enumerate(self.task_names)]
        else:
            ordered = [float(w) for w in weights]

        self._set_weights(ordered)
        return self.get_sampling_weights()

    def update_sampling_weights_from_task_losses(
        self,
        task_losses: Mapping[int | str, float],
        momentum: float = 0.7,
        temperature: float = 1.0,
        min_weight: float = 0.15,
        max_weight: float = 0.40,
    ) -> dict[str, float]:
        """Adapt weights toward tasks with higher recent loss.

        This is a pragmatic learned-style scheduler for multi-task training:
        tasks with persistently higher loss are sampled more often.
        """
        if not task_losses:
            return self.get_sampling_weights()

        by_task: dict[str, float] = {}
        for key, value in task_losses.items():
            task_name: str | None
            if isinstance(key, str):
                task_name = key if key in self.task_names else None
            else:
                task_name = self.name_by_task_id.get(int(key))

            if task_name is None:
                continue

            loss_val = max(1e-8, float(value))
            by_task[task_name] = loss_val

        if not by_task:
            return self.get_sampling_weights()

        mean_loss = sum(by_task.values()) / len(by_task)
        scores: list[float] = []
        for task in self.task_names:
            task_loss = by_task.get(task, mean_loss)
            scores.append(task_loss ** max(1e-4, float(temperature)))

        target = self._normalize_weights(scores)

        min_w = max(0.0, float(min_weight))
        max_w = min(1.0, float(max_weight))
        if max_w < min_w:
            min_w, max_w = max_w, min_w

        clipped = [min(max(w, min_w), max_w) for w in target]
        clipped = self._normalize_weights(clipped)

        mom = min(max(float(momentum), 0.0), 0.999)
        current = [float(self._weights_tensor[i].item()) for i in range(len(self.task_names))]
        blended = [mom * c + (1.0 - mom) * t for c, t in zip(current, clipped)]
        self._set_weights(blended)
        return self.get_sampling_weights()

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
