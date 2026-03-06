"""
taskcond_diffusion.evaluation
==============================
Metric computation and evaluation pipeline.

Metrics implemented:
    - PSNR  (Peak Signal-to-Noise Ratio)
    - SSIM  (Structural Similarity Index)
    - LPIPS (Learned Perceptual Image Patch Similarity — Zhang et al., 2018)
    - FID   (Fréchet Inception Distance — for distribution-level quality)

Public API::

    from taskcond_diffusion.evaluation import Evaluator
    from taskcond_diffusion.evaluation import compute_psnr, compute_ssim, compute_lpips
"""

from taskcond_diffusion.evaluation.evaluator import Evaluator
from taskcond_diffusion.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim

__all__ = ["Evaluator", "compute_psnr", "compute_ssim", "compute_lpips"]
