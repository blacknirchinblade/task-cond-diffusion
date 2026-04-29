"""Image degradation generation for restoration training."""

from data.degradations.degradation_engine import (
    BaseDegradation,
    DegradationFactory,
    GaussianNoiseDegradation,
    PoissonNoiseDegradation,
    SaltPepperDegradation,
    JPEGDegradation,
    MotionBlurDegradation,
    DownsampleDegradation,
    LowLightDegradation,
    MixedDegradation,
)
from data.degradations.blur import GaussianBlurDegradation
from data.degradations.downsample import BicubicDownsampleDegradation
from data.degradations.pipeline import DegradationPipeline, TASK_ID_TO_NAME, TASK_NAME_TO_ID

__all__ = [
    "BaseDegradation",
    "DegradationFactory",
    "GaussianNoiseDegradation",
    "PoissonNoiseDegradation",
    "SaltPepperDegradation",
    "JPEGDegradation",
    "MotionBlurDegradation",
    "DownsampleDegradation",
    "LowLightDegradation",
    "MixedDegradation",
    # Additional exports for test compatibility
    "GaussianBlurDegradation",
    "BicubicDownsampleDegradation",
    "DegradationPipeline",
    "TASK_ID_TO_NAME",
    "TASK_NAME_TO_ID",
]
