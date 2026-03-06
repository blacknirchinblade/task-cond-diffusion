"""
taskcond_diffusion.evaluation
==============================
Metric computation and evaluation pipeline. PSNR, SSIM, LPIPS.

References
----------
- SSIM (Wang et al., IEEE TIP 2004). DOI:10.1109/TIP.2003.819861
- LPIPS (Zhang et al., CVPR 2018). arXiv:1801.03924
- Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826

Public API::

    from taskcond_diffusion.evaluation import (
        compute_psnr,
        compute_ssim,
        compute_lpips,
        Evaluator,
    )
"""

from taskcond_diffusion.evaluation.metrics import compute_psnr, compute_ssim, compute_lpips
from taskcond_diffusion.evaluation.evaluator import Evaluator

__all__ = [
    "compute_psnr",
    "compute_ssim",
    "compute_lpips",
    "Evaluator",
]
