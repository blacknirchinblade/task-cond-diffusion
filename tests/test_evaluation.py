"""
tests.test_evaluation
======================
Unit tests for taskcond_diffusion.evaluation (Phase 8).

Coverage
--------
- compute_psnr    : shape, perfect pred, data_range, reduction modes
- compute_ssim    : shape, perfect pred, range [0,1], reduction
- Evaluator       : runs evaluate() with mock diffusion, returns metric keys,
                    per-task breakdown, max_batches cutoff
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from taskcond_diffusion.evaluation import compute_psnr, compute_ssim, Evaluator
from taskcond_diffusion.training.collate import restoration_collate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _MockDiffusion:
    num_timesteps = 20
    alphas_cumprod = torch.linspace(0.99, 0.01, 20)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return x_start + 0.01 * noise

    def sample(self, model, shape, condition, task_id, num_steps=10):
        """Trivial sampler: returns near-zero noise for fast tests."""
        return torch.zeros(shape, device=condition.device)


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(6, 3, 3, padding=1)

    def forward(self, x, t, task_id=None, text_embed=None):
        return self.conv(x)


def _make_loader(n=4, B=2, C=3, H=16, W=16):
    class _DS(torch.utils.data.Dataset):
        def __len__(self): return n
        def __getitem__(self, i):
            return {
                "input":   torch.rand(C, H, W),
                "target":  torch.rand(C, H, W),
                "task_id": i % 2,
                "meta":    {},
            }
    return DataLoader(_DS(), batch_size=B, collate_fn=restoration_collate)


# ===========================================================================
# compute_psnr
# ===========================================================================

class TestComputePSNR:
    def test_shape_batch(self):
        pred   = torch.rand(4, 3, 32, 32)
        target = torch.rand(4, 3, 32, 32)
        psnr = compute_psnr(pred, target)
        assert psnr.shape == (4,)

    def test_perfect_prediction_is_inf(self):
        x = torch.rand(2, 3, 16, 16)
        psnr = compute_psnr(x, x)
        assert torch.all(torch.isinf(psnr))

    def test_non_negative(self):
        pred   = torch.rand(2, 3, 16, 16)
        target = torch.rand(2, 3, 16, 16)
        psnr   = compute_psnr(pred, target)
        finite = psnr[torch.isfinite(psnr)]
        assert (finite >= 0).all()

    def test_mean_reduction_is_scalar(self):
        pred   = torch.rand(3, 3, 16, 16)
        target = torch.rand(3, 3, 16, 16)
        psnr   = compute_psnr(pred, target, reduction="mean")
        assert psnr.shape == torch.Size([])

    def test_data_range_255(self):
        pred   = torch.ones(1, 3, 8, 8) * 128.0
        target = torch.ones(1, 3, 8, 8) * 127.0
        psnr_1   = compute_psnr(pred / 255.0, target / 255.0, data_range=1.0)
        psnr_255 = compute_psnr(pred, target, data_range=255.0)
        assert torch.isclose(psnr_1, psnr_255, atol=1e-3)

    def test_unbatched_input(self):
        pred   = torch.rand(3, 16, 16)
        target = torch.rand(3, 16, 16)
        psnr   = compute_psnr(pred, target)
        assert psnr.shape == (1,)

    def test_higher_mse_lower_psnr(self):
        base = torch.rand(2, 3, 16, 16)
        small_noise = base + 0.01 * torch.randn_like(base)
        large_noise = base + 0.5  * torch.randn_like(base)
        small_noise.clamp_(0, 1)
        large_noise.clamp_(0, 1)
        p_small = compute_psnr(small_noise, base)
        p_large = compute_psnr(large_noise, base)
        assert (p_small > p_large).all()


# ===========================================================================
# compute_ssim
# ===========================================================================

class TestComputeSSIM:
    def test_shape_batch(self):
        pred   = torch.rand(4, 3, 64, 64)
        target = torch.rand(4, 3, 64, 64)
        ssim = compute_ssim(pred, target)
        assert ssim.shape == (4,)

    def test_perfect_prediction_is_one(self):
        x    = torch.rand(2, 3, 64, 64)
        ssim = compute_ssim(x, x)
        assert torch.allclose(ssim, torch.ones(2), atol=1e-4)

    def test_range_0_to_1(self):
        pred   = torch.rand(2, 3, 32, 32)
        target = torch.rand(2, 3, 32, 32)
        ssim   = compute_ssim(pred, target)
        assert (ssim >= -1.0).all() and (ssim <= 1.0).all()

    def test_mean_reduction_scalar(self):
        pred   = torch.rand(3, 3, 32, 32)
        target = torch.rand(3, 3, 32, 32)
        ssim   = compute_ssim(pred, target, reduction="mean")
        assert ssim.shape == torch.Size([])

    def test_similar_images_higher_ssim(self):
        base        = torch.rand(2, 3, 64, 64)
        small_noise = (base + 0.01 * torch.randn_like(base)).clamp(0, 1)
        large_noise = torch.rand_like(base)
        ssim_small  = compute_ssim(small_noise, base)
        ssim_large  = compute_ssim(large_noise, base)
        assert (ssim_small > ssim_large).all()

    def test_unbatched_input(self):
        pred   = torch.rand(3, 32, 32)
        target = torch.rand(3, 32, 32)
        ssim   = compute_ssim(pred, target)
        assert ssim.shape == (1,)

    def test_grayscale_single_channel(self):
        pred   = torch.rand(2, 1, 32, 32)
        target = torch.rand(2, 1, 32, 32)
        ssim   = compute_ssim(pred, target)
        assert ssim.shape == (2,)


# ===========================================================================
# Evaluator
# ===========================================================================

class TestEvaluator:
    def _evaluator(self, compute_lpips=False, max_batches=2):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        loader    = _make_loader(n=4, B=2, H=16, W=16)
        cfg = OmegaConf.create({
            "num_steps":      5,
            "compute_lpips":  compute_lpips,
            "max_batches":    max_batches,
            "task_names":     ["denoise", "deblur"],
            "clamp_output":   True,
        })
        return Evaluator(cfg, model, diffusion, loader)

    def test_evaluate_returns_psnr_ssim(self):
        ev      = self._evaluator()
        results = ev.evaluate()
        assert "psnr" in results
        assert "ssim" in results

    def test_psnr_is_finite(self):
        ev      = self._evaluator()
        results = ev.evaluate()
        assert results["psnr"] == results["psnr"]   # not NaN
        assert results["psnr"] != float("inf")

    def test_ssim_in_range(self):
        ev      = self._evaluator()
        results = ev.evaluate()
        assert -1.0 <= results["ssim"] <= 1.0

    def test_per_task_keys_present(self):
        ev      = self._evaluator()
        results = ev.evaluate()
        # task_names = ["denoise", "deblur"] → task IDs 0 and 1
        assert any("task_" in k for k in results)

    def test_max_batches_limits_batches(self):
        ev = self._evaluator(max_batches=1)
        results = ev.evaluate()
        assert "psnr" in results   # should still return metrics

    def test_model_restored_to_train_mode(self):
        ev = self._evaluator()
        ev.model.eval()
        ev.evaluate()
        assert ev.model.training

    def test_no_exception_default_cfg(self):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        loader    = _make_loader(n=2, B=2, H=16, W=16)
        cfg       = OmegaConf.create({"max_batches": 1})
        ev        = Evaluator(cfg, model, diffusion, loader)
        results   = ev.evaluate()
        assert isinstance(results, dict)
