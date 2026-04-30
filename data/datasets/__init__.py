"""
data.datasets
=================================
PyTorch Dataset implementations for all four restoration tasks.

References
----------
- PromptIR (Potlapalli et al., NeurIPS 2023): multi-task training. arXiv:2306.13090
- All-in-One (Li et al., CVPR 2022): joint degradation training. arXiv:2203.04950

Public API::

    from data.datasets import (
        BaseRestorationDataset,
        DenoiseDataset,
        DeblurDataset,
        SuperResDataset,
        LowLightDataset,
        UniversalRestorationDataset,
    )
"""

from data.datasets.base import BaseRestorationDataset
from data.datasets.denoise import DenoiseDataset
from data.datasets.deblur import DeblurDataset
from data.datasets.superres import SuperResDataset
from data.datasets.lowlight import LowLightDataset
from data.datasets.universal import UniversalRestorationDataset

__all__ = [
    "BaseRestorationDataset",
    "DenoiseDataset",
    "DeblurDataset",
    "SuperResDataset",
    "LowLightDataset",
    "UniversalRestorationDataset",
]
