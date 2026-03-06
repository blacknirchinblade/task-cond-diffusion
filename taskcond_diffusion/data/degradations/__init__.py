"""
taskcond_diffusion.data.degradations
=====================================
Degradation operators applied online during training.

References
----------
- DnCNN (Zhang et al., IEEE TIP 2017): noise degradation protocol.
- GoPro / Nah et al. (CVPR 2017): motion blur protocol.
- SR3 (Saharia et al., TPAMI 2022): bicubic SR degradation.
- LOL (Wei et al., BMVC 2018): low-light degradation.
- PromptIR (Potlapalli et al., NeurIPS 2023): mixed-degradation training.

Public API::

    from taskcond_diffusion.data.degradations import (
        GaussianNoiseDegradation,
        PoissonNoiseDegradation,
        SaltPepperDegradation,
        JPEGDegradation,
        MotionBlurDegradation,
        GaussianBlurDegradation,
        BicubicDownsampleDegradation,
        LowLightDegradation,
        DegradationPipeline,
        TASK_ID_TO_NAME,
        TASK_NAME_TO_ID,
    )
"""

from taskcond_diffusion.data.degradations.noise import (
    GaussianNoiseDegradation,
    JPEGDegradation,
    PoissonNoiseDegradation,
    SaltPepperDegradation,
)
from taskcond_diffusion.data.degradations.blur import (
    GaussianBlurDegradation,
    MotionBlurDegradation,
)
from taskcond_diffusion.data.degradations.downsample import BicubicDownsampleDegradation
from taskcond_diffusion.data.degradations.lowlight import LowLightDegradation
from taskcond_diffusion.data.degradations.pipeline import (
    DegradationPipeline,
    TASK_ID_TO_NAME,
    TASK_NAME_TO_ID,
)

__all__ = [
    # Noise
    "GaussianNoiseDegradation",
    "PoissonNoiseDegradation",
    "SaltPepperDegradation",
    "JPEGDegradation",
    # Blur
    "MotionBlurDegradation",
    "GaussianBlurDegradation",
    # Super-resolution
    "BicubicDownsampleDegradation",
    # Low-light
    "LowLightDegradation",
    # Pipeline
    "DegradationPipeline",
    "TASK_ID_TO_NAME",
    "TASK_NAME_TO_ID",
]
