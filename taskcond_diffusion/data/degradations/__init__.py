"""
taskcond_diffusion.data.degradations
=====================================
Degradation operators applied online during training.

Public API (available after Phase 2 implementation)::

    from taskcond_diffusion.data.degradations import (
        GaussianNoiseDegradation, MotionBlurDegradation,
        BicubicDownsampleDegradation, LowLightDegradation,
        DegradationPipeline,
    )
"""
