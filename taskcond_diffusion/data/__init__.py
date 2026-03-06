"""
taskcond_diffusion.data
=======================
Dataset classes, degradation operators, and DataLoader factories for all
image-restoration tasks.

Public API::

    from taskcond_diffusion.data import build_dataset, build_dataloader
    from taskcond_diffusion.data.datasets import (
        BaseRestorationDataset,
        DenoiseDataset,
        DeblurDataset,
        SuperResDataset,
        LowLightDataset,
        UniversalRestorationDataset,
    )
    from taskcond_diffusion.data.degradations import (
        DegradationPipeline,
        TASK_ID_TO_NAME,
        TASK_NAME_TO_ID,
    )
"""

from taskcond_diffusion.data.factory import build_dataset, build_dataloader

__all__ = [
    "build_dataset",
    "build_dataloader",
]
