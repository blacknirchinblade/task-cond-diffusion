"""
taskcond_diffusion.diffusion
=============================
Forward and reverse Gaussian diffusion process.

References:
    - DDPM: Ho et al., NeurIPS 2020. arXiv:2006.11239
    - DDIM: Song et al., ICLR 2021. arXiv:2010.02502
    - DPM-Solver: Lu et al., NeurIPS 2022. arXiv:2206.00927

Public API (available after Phase 1 implementation)::

    from taskcond_diffusion.diffusion import GaussianDiffusion, DDIMSampler, NoiseSchedule
"""
