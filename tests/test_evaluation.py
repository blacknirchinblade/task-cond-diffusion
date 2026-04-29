"""
tests.test_evaluation
======================
Unit tests for evaluation metrics and PerTaskEvaluator.

Run::

    cd TaskCondDiff
    pytest tests/test_evaluation.py -v
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from evaluation import (
    psnr, psnr_batch, ssim, ssim_batch,
    to_01, mae_batch, LPIPSMetric,
    PerTaskEvaluator,
)
from data.dataloader_factory import _restoration_collate


# ─── Fixtures ────────────────────────────────────────────────────────────────

class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, x, t, condition, task_id=None):
        return self.conv(x)


class _DummyDataset(Dataset):
    def __init__(self, n=4, C=3, H=16, W=16):
        self.n, self.C, self.H, self.W = n, C, H, W
    def __len__(self): return self.n
    def __getitem__(self, i):
        return {
            "clean": torch.rand(self.C, self.H, self.W),
            "degraded": torch.rand(self.C, self.H, self.W),
            "task_id": i % 2,
            "path": f"img_{i}.png",
            "meta": {},
        }


class _MockDiffusion:
    """Mock diffusion that returns the condition as output."""
    num_timesteps = 20

    def __init__(self):
        self.config = type("Cfg", (), {
            "sampling": type("Samp", (), {
                "method": "ddim", "ddim_steps": 5, "ddim_eta": 0.0
            })()
        })()
        self.schedule = type("Sched", (), {
            "alphas_cumprod": torch.linspace(0.99, 0.01, 20),
            "sqrt_alphas_cumprod": torch.sqrt(torch.linspace(0.99, 0.01, 20)),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1 - torch.linspace(0.99, 0.01, 20)),
        })()

    def predict_x0_from_noise(self, x_t, t, noise):
        return x_t

    def p_sample_loop(self, model, shape, condition, task_id=None, progress=True):
        return condition

    def ddim_sample(self, model, shape, condition, task_id=None,
                    steps=10, eta=0.0, progress=True):
        return condition

    def sample(self, model, shape, condition, task_id=None, method=None):
        return condition


def _make_loader(n=4, B=2, C=3, H=64, W=64):
    return DataLoader(
        _DummyDataset(n=n, C=C, H=H, W=W),
        batch_size=B,
        collate_fn=_restoration_collate,
    )


# ─── to_01 ───────────────────────────────────────────────────────────────────

class TestTo01:
    def test_minus1_to_1_to_0_1(self):
        x = torch.tensor([-1.0, 0.0, 1.0])
        out = to_01(x, vmin=-1.0, vmax=1.0)
        assert torch.allclose(out, torch.tensor([0.0, 0.5, 1.0]))

    def test_clamps_values(self):
        x = torch.tensor([-2.0, 0.5, 2.0])
        out = to_01(x)
        assert out.min() >= 0.0
        assert out.max() <= 1.0


# ─── PSNR ─────────────────────────────────────────────────────────────────────

class TestPSNR:
    def test_batch_shape(self):
        pred = torch.rand(4, 3, 32, 32)
        target = torch.rand(4, 3, 32, 32)
        psnr_vals = psnr_batch(pred, target)
        assert psnr_vals.shape == (4,)

    def test_perfect_prediction_is_inf(self):
        x = torch.rand(2, 3, 16, 16)
        psnr_vals = psnr_batch(x, x)
        # With eps=1e-10 in denominator, perfect predictions yield ~100 dB
        assert (psnr_vals > 90).all()  # effectively "infinite" for practical purposes

    def test_mean_reduction_scalar(self):
        pred = torch.rand(3, 3, 16, 16)
        target = torch.rand(3, 3, 16, 16)
        val = psnr(pred, target)
        assert val.shape == torch.Size([])

    def test_higher_mse_lower_psnr(self):
        base = torch.rand(2, 3, 16, 16)
        small_noise = (base + 0.01 * torch.randn_like(base)).clamp(0, 1)
        large_noise = (base + 0.5 * torch.randn_like(base)).clamp(0, 1)
        p_small = psnr_batch(small_noise, base)
        p_large = psnr_batch(large_noise, base)
        assert (p_small > p_large).all()

    def test_non_negative_for_similar_images(self):
        base = torch.rand(2, 3, 16, 16)
        noisy = base + 0.001 * torch.randn_like(base)
        val = psnr_batch(noisy.clamp(0, 1), base)
        assert (val >= 0).all()


# ─── SSIM ─────────────────────────────────────────────────────────────────────

class TestSSIM:
    def test_batch_shape(self):
        pred = torch.rand(4, 3, 64, 64)
        target = torch.rand(4, 3, 64, 64)
        ssim_vals = ssim_batch(pred, target)
        assert ssim_vals.shape == (4,)

    def test_perfect_prediction_is_one(self):
        x = torch.rand(2, 3, 64, 64)
        ssim_vals = ssim_batch(x, x)
        assert torch.allclose(ssim_vals, torch.ones(2), atol=1e-4)

    def test_mean_reduction_scalar(self):
        pred = torch.rand(3, 3, 32, 32)
        target = torch.rand(3, 3, 32, 32)
        val = ssim(pred, target)
        assert val.shape == torch.Size([])

    def test_similar_images_higher_ssim(self):
        base = torch.rand(2, 3, 64, 64)
        small_noise = (base + 0.01 * torch.randn_like(base)).clamp(0, 1)
        random_img = torch.rand_like(base)
        ssim_small = ssim_batch(small_noise, base)
        ssim_rand = ssim_batch(random_img, base)
        assert (ssim_small > ssim_rand).all()

    def test_range(self):
        pred = torch.rand(2, 3, 32, 32)
        target = torch.rand(2, 3, 32, 32)
        ssim_vals = ssim_batch(pred, target)
        assert (ssim_vals >= -1.0).all() and (ssim_vals <= 1.0).all()

    def test_grayscale_single_channel(self):
        pred = torch.rand(2, 1, 32, 32)
        target = torch.rand(2, 1, 32, 32)
        ssim_vals = ssim_batch(pred, target)
        assert ssim_vals.shape == (2,)


# ─── MAE ──────────────────────────────────────────────────────────────────────

class TestMAE:
    def test_perfect_prediction_zero(self):
        x = torch.rand(2, 3, 16, 16)
        mae = mae_batch(x, x)
        assert torch.allclose(mae, torch.zeros(2), atol=1e-6)

    def test_shape(self):
        pred = torch.rand(4, 3, 32, 32)
        target = torch.rand(4, 3, 32, 32)
        assert mae_batch(pred, target).shape == (4,)

    def test_known_value(self):
        pred = torch.ones(1, 1, 2, 2)
        target = torch.zeros(1, 1, 2, 2)
        assert mae_batch(pred, target).item() == pytest.approx(1.0)


# ─── PerTaskEvaluator ─────────────────────────────────────────────────────────

class TestPerTaskEvaluator:
    def _evaluator(self):
        model = _TinyModel()
        diffusion = _MockDiffusion()
        loader = _make_loader(n=4, B=2, H=64, W=64)
        cfg = OmegaConf.create({
            "diffusion": {
                "num_timesteps": 20, "beta_schedule": "linear",
                "beta_start": 1e-4, "beta_end": 0.02,
                "sampling": {"method": "ddim", "ddim_steps": 5, "ddim_eta": 0.0},
            },
            "data": {"value_range": [0.0, 1.0]},
            "model": {},
            "output_dir": "results/test_eval",
        })
        evaluator = PerTaskEvaluator(model, cfg, device=torch.device("cpu"))
        # Disable LPIPS — AlexNet needs >= 224x224 images
        evaluator.lpips_metric = None
        return evaluator, {"denoise": loader}

    def test_evaluate_task_returns_dict(self):
        evaluator, loaders = self._evaluator()
        results = evaluator.evaluate_task(loaders["denoise"], "denoise")
        assert "psnr" in results
        assert "ssim" in results
        assert "mae" in results

    def test_psnr_is_finite(self):
        evaluator, loaders = self._evaluator()
        results = evaluator.evaluate_task(loaders["denoise"], "denoise")
        assert results["psnr"] == results["psnr"]  # not NaN
        assert results["psnr"] != float("inf")

    def test_ssim_in_range(self):
        evaluator, loaders = self._evaluator()
        results = evaluator.evaluate_task(loaders["denoise"], "denoise")
        assert -1.0 <= results["ssim"] <= 1.0

    def test_evaluate_all_tasks(self):
        evaluator, loaders = self._evaluator()
        results = evaluator.evaluate_all_tasks(loaders)
        assert "denoise" in results
        assert "psnr" in results["denoise"]

    def test_model_in_eval_mode(self):
        evaluator, loaders = self._evaluator()
        evaluator.model.train()
        evaluator.evaluate_task(loaders["denoise"], "denoise")
        assert not evaluator.model.training
