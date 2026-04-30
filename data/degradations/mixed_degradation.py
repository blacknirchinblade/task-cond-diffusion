"""Mixed degradation pipeline for noise-robust training.

Extension 3: Composes multiple degradation types randomly per sample,
improving model robustness to unseen noise distributions.

Reference:
    - All-in-One (Li et al., CVPR 2022) for mixed degradation strategy
    - Palette limitation: single degradation type per model
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np
from omegaconf import DictConfig

from data.degradations.degradation_engine import DegradationFactory


class MixedDegradationPipeline:
    """Applies a random composition of multiple degradation types.

    For each sample, selects a random subset of configured degradation types
    and applies them sequentially. This forces the model to handle diverse
    and compounded corruptions.

    Args:
        config: Data config containing ``degradation.robust`` section with
            ``noise_types`` list and per-type parameters.
    """

    def __init__(self, config: DictConfig) -> None:
        self.robust_cfg = config.data.degradation.robust
        self.noise_types = list(self.robust_cfg.noise_types)
        self.factory = DegradationFactory(config.data.degradation.robust)

    def __call__(
        self,
        image: np.ndarray,
        min_degradations: int = 1,
        max_degradations: int = 2,
    ) -> np.ndarray:
        """Apply a random composition of degradations.

        Args:
            image: Clean image as float32 array in ``[0, 1]``, shape ``(H, W, C)``.
            min_degradations: Minimum number of degradations to apply.
            max_degradations: Maximum number of degradations to apply.

        Returns:
            Degraded image as float32 array in ``[0, 1]``.
        """
        n = random.randint(
            min_degradations, min(max_degradations, len(self.noise_types))
        )
        selected = random.sample(self.noise_types, n)

        result = image.copy()
        for noise_type in selected:
            degradation = self.factory.create(noise_type)
            result = degradation(result)

        return result
