"""
data.degradations.pipeline
==============================================
Registry-based degradation pipeline factory.

Maps task names → degradation operators, with support for:

- Single deterministic degradation per task.
- Mixed-degradation training (randomly samples from a pool).
- Config-driven: no hardcoded operator or parameter defaults.

Task ID mapping (must match ``configs/base/dataset.yaml``)::

    0 → denoise
    1 → deblur
    2 → superres
    3 → lowlight

References
----------
- PromptIR (Potlapalli et al., NeurIPS 2023): multi-degradation training
  strategy. arXiv:2306.13090
- All-in-One (Li et al., CVPR 2022): universal restoration framework.
  arXiv:2203.04950

Example
-------
>>> from omegaconf import OmegaConf
>>> pipeline = DegradationPipeline.build("denoise", cfg.data.degradation)
>>> degraded, meta = pipeline(clean_image)
"""

from __future__ import annotations

from typing import Callable

import torch
from omegaconf import DictConfig

from data.degradations.blur import (
    GaussianBlurDegradation,
    MotionBlurDegradation,
)
from data.degradations.downsample import BicubicDownsampleDegradation
from data.degradations.lowlight import LowLightDegradation
from data.degradations.noise import (
    GaussianNoiseDegradation,
    JPEGDegradation,
    PoissonNoiseDegradation,
    SaltPepperDegradation,
)


# ---------------------------------------------------------------------------
# Type alias for a degradation operator
# ---------------------------------------------------------------------------
DegradationFn = Callable[[torch.Tensor], tuple[torch.Tensor, dict]]

# ---------------------------------------------------------------------------
# Task ID → string name mapping (single source of truth)
# ---------------------------------------------------------------------------
TASK_ID_TO_NAME: dict[int, str] = {
    0: "denoise",
    1: "deblur",
    2: "superres",
    3: "lowlight",
}

TASK_NAME_TO_ID: dict[str, int] = {v: k for k, v in TASK_ID_TO_NAME.items()}


class DegradationPipeline:
    """Config-driven degradation pipeline for a single task.

    Instantiate via the class method :meth:`build` rather than directly.

    Parameters
    ----------
    operator : DegradationFn
        A callable that maps ``(image: Tensor) → (degraded: Tensor, meta: dict)``.
    task_name : str
        Human-readable task name for logging.

    Example
    -------
    >>> pipeline = DegradationPipeline.build("denoise", cfg.data.degradation)
    >>> degraded, meta = pipeline(clean)
    """

    def __init__(self, operator: DegradationFn, task_name: str) -> None:
        self._operator = operator
        self.task_name = task_name

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """Apply the degradation operator to an image.

        Parameters
        ----------
        image : torch.Tensor
            Clean image of shape ``(C, H, W)`` in ``[0, 1]``.

        Returns
        -------
        tuple[torch.Tensor, dict]
            ``(degraded_image, metadata)``.
        """
        return self._operator(image)

    def __repr__(self) -> str:
        return (
            f"DegradationPipeline("
            f"task='{self.task_name}', "
            f"operator={self._operator!r})"
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, task: str, cfg: DictConfig) -> "DegradationPipeline":
        """Build a ``DegradationPipeline`` for the given task.

        Parameters
        ----------
        task : str
            One of ``"denoise"``, ``"deblur"``, ``"superres"``, ``"lowlight"``.
        cfg : DictConfig
            Full ``data.degradation`` config node.  Must contain a sub-node
            named after ``task`` (e.g. ``cfg.denoise``, ``cfg.deblur``, …).

        Returns
        -------
        DegradationPipeline
            Ready-to-call pipeline.

        Raises
        ------
        ValueError
            If ``task`` is unknown or config node is missing.

        Example
        -------
        >>> # In YAML: data.degradation.denoise.noise_type = "gaussian"
        >>> pipeline = DegradationPipeline.build("denoise", cfg.data.degradation)
        """
        task = task.lower()

        builders = {
            "denoise": cls._build_denoise,
            "deblur":  cls._build_deblur,
            "superres": cls._build_superres,
            "lowlight": cls._build_lowlight,
        }

        if task not in builders:
            raise ValueError(
                f"Unknown task '{task}'. "
                f"Choose from {list(builders.keys())}."
            )

        task_cfg = cfg.get(task, None)
        if task_cfg is None:
            # Dataset classes pass their per-task config directly, while some
            # tests/scripts pass the full data.degradation config with task keys.
            task_cfg = cfg
        operator = builders[task](task_cfg)
        return cls(operator, task_name=task)

    # ------------------------------------------------------------------
    # Per-task builder helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_denoise(cfg: DictConfig) -> DegradationFn:
        """Build denoising degradation.

        Selects operator based on ``cfg.noise_type``:

        - ``"gaussian"``    : :class:`GaussianNoiseDegradation`
        - ``"poisson"``     : :class:`PoissonNoiseDegradation`
        - ``"salt_pepper"`` : :class:`SaltPepperDegradation`
        - ``"jpeg"``        : :class:`JPEGDegradation`
        - ``"mixed"``       : randomly samples from {gaussian, poisson,
          salt_pepper, jpeg} at each call — used for noise-robust training
          (Extension 3 of this project).
        """
        noise_type_cfg = cfg.get("noise_type", None)
        if noise_type_cfg is None:
            noise_types = list(cfg.get("noise_types", []))
            noise_type = (
                "mixed"
                if len(noise_types) > 1
                else (noise_types[0] if noise_types else "gaussian")
            )
        else:
            noise_type = str(noise_type_cfg)

        if noise_type == "gaussian":
            return GaussianNoiseDegradation(cfg)
        if noise_type == "poisson":
            return PoissonNoiseDegradation(cfg)
        if noise_type == "salt_pepper":
            return SaltPepperDegradation(cfg)
        if noise_type == "jpeg":
            return JPEGDegradation(cfg)
        if noise_type == "mixed":
            return _MixedNoiseDegradation(cfg)

        raise ValueError(
            f"Unknown noise_type '{noise_type}' in denoise config. "
            "Choose from: gaussian, poisson, salt_pepper, jpeg, mixed."
        )

    @staticmethod
    def _build_deblur(cfg: DictConfig) -> DegradationFn:
        """Build deblurring degradation.

        For real GoPro pairs, degradation is identity (pairs loaded from disk).
        For synthetic: ``MotionBlurDegradation`` or ``GaussianBlurDegradation``.
        """
        blur_type: str = str(cfg.get("blur_type", "motion"))

        if blur_type == "motion":
            return MotionBlurDegradation(cfg)
        if blur_type == "gaussian":
            return GaussianBlurDegradation(cfg)
        if blur_type == "real":
            # Return identity — pairs come from GoPro disk
            return _IdentityDegradation("real_blur")

        raise ValueError(
            f"Unknown blur_type '{blur_type}'. "
            "Choose from: motion, gaussian, real."
        )

    @staticmethod
    def _build_superres(cfg: DictConfig) -> DegradationFn:
        """Build super-resolution degradation (bicubic downsampling)."""
        return BicubicDownsampleDegradation(cfg)

    @staticmethod
    def _build_lowlight(cfg: DictConfig) -> DegradationFn:
        """Build low-light degradation.

        If ``cfg.lowlight_type == "real"``, returns identity
        (pairs loaded from disk: LOL, SID).  Otherwise applies synthetic
        gamma+exposure degradation.
        """
        lowlight_type: str = str(cfg.get("lowlight_type", "synthetic"))

        if lowlight_type == "synthetic":
            return LowLightDegradation(cfg)
        if lowlight_type == "real":
            return _IdentityDegradation("real_lowlight")

        raise ValueError(
            f"Unknown lowlight_type '{lowlight_type}'. "
            "Choose from: synthetic, real."
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

class _IdentityDegradation:
    """Pass-through operator for real paired datasets.

    Used when degraded/clean pairs are loaded from disk (e.g. GoPro,
    LOL, SID) and no synthetic degradation is needed.
    """

    def __init__(self, name: str = "identity") -> None:
        self._name = name

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        return image, {"degradation_type": self._name}

    def __repr__(self) -> str:
        return f"_IdentityDegradation(name='{self._name}')"


class _MixedNoiseDegradation:
    """Samples one noise type per call using configurable weights.

    Used for noise-robust training (Extension 3) as described in:
    - PromptIR (Potlapalli et al., NeurIPS 2023). arXiv:2306.13090

    Randomly selects from {Gaussian, Poisson, SaltPepper, JPEG} using
    weights from config (noise_type_weights). Defaults to uniform if not specified.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self._ops = [
            GaussianNoiseDegradation(cfg),
            PoissonNoiseDegradation(cfg),
            SaltPepperDegradation(cfg),
            JPEGDegradation(cfg),
        ]
        # Get weights from config, default to uniform distribution
        weights = cfg.get("noise_type_weights", None)
        if weights is not None:
            self._weights = list(weights)
            # Normalize weights to sum to 1
            total = sum(self._weights)
            if total > 0:
                self._weights = [w / total for w in self._weights]
            else:
                self._weights = [0.25, 0.25, 0.25, 0.25]
        else:
            self._weights = [0.25, 0.25, 0.25, 0.25]  # uniform

    def __call__(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        import random
        op = random.choices(self._ops, weights=self._weights, k=1)[0]
        return op(image)

    def __repr__(self) -> str:
        names = [type(op).__name__ for op in self._ops]
        return f"_MixedNoiseDegradation(pool={names}, weights={self._weights})"
