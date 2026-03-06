"""
taskcond_diffusion.data.degradations
=====================================
Degradation operators applied online during training.

Each degradation is a callable that takes a clean PIL image or
``torch.Tensor`` and returns a degraded version along with any
metadata required by the loss (e.g. noise level σ).

Public API::

    from taskcond_diffusion.data.degradations import (
        GaussianNoiseDegradation,
        PoissonNoiseDegradation,
        SaltPepperDegradation,
        JPEGDegradation,
        MotionBlurDegradation,
        BicubicDownsampleDegradation,
        LowLightDegradation,
        DegradationPipeline,
    )
"""

from taskcond_diffusion.data.degradations.blur import MotionBlurDegradation
from taskcond_diffusion.data.degradations.downsample import BicubicDownsampleDegradation
from taskcond_diffusion.data.degradations.lowlight import LowLightDegradation
from taskcond_diffusion.data.degradations.noise import (
    GaussianNoiseDegradation,
    JPEGDegradation,
    PoissonNoiseDegradation,
    SaltPepperDegradation,
)
from taskcond_diffusion.data.degradations.pipeline import DegradationPipeline

__all__ = [
    "GaussianNoiseDegradation",
    "PoissonNoiseDegradation",
    "SaltPepperDegradation",
    "JPEGDegradation",
    "MotionBlurDegradation",
    "BicubicDownsampleDegradation",
    "LowLightDegradation",
    "DegradationPipeline",
]
