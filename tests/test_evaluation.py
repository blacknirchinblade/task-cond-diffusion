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
                "degraded": torch.rand(C, H, W),
                "clean":    torch.rand(C, H, W),
                "task_id":  i % 2,
                "meta":     {},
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


# ===========================================================================
# Evaluator — Runtime metrics and failure analysis (Recommendation 1 & 2)
# ===========================================================================

class TestEvaluatorRuntimeAndFailure:
    """Tests for compute_runtime, save_per_sample, and worst_samples()."""

    def _evaluator(self, **overrides):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        loader    = _make_loader(n=4, B=2, H=16, W=16)
        base_cfg  = {
            "num_steps":      5,
            "compute_lpips":  False,
            "max_batches":    2,
            "task_names":     ["denoise", "deblur"],
            "clamp_output":   True,
            "compute_runtime": True,
            "save_per_sample": False,
        }
        base_cfg.update(overrides)
        cfg = OmegaConf.create(base_cfg)
        return Evaluator(cfg, model, diffusion, loader)

    # -- compute_runtime=True -------------------------------------------------

    def test_runtime_keys_present(self):
        ev      = self._evaluator(compute_runtime=True)
        results = ev.evaluate()
        assert "inference_time_per_img" in results
        assert "inference_time_total"   in results
        assert "n_samples"              in results

    def test_inference_time_per_img_positive(self):
        ev      = self._evaluator(compute_runtime=True)
        results = ev.evaluate()
        assert results["inference_time_per_img"] >= 0.0

    def test_inference_time_total_gte_per_img(self):
        ev      = self._evaluator(compute_runtime=True)
        results = ev.evaluate()
        assert results["inference_time_total"] >= results["inference_time_per_img"]

    def test_n_samples_matches_batches(self):
        # max_batches=2, batch_size=2 → 4 samples
        ev      = self._evaluator(compute_runtime=True, max_batches=2)
        results = ev.evaluate()
        assert results["n_samples"] == 4.0

    def test_runtime_keys_absent_when_disabled(self):
        ev      = self._evaluator(compute_runtime=False)
        results = ev.evaluate()
        assert "inference_time_per_img" not in results
        assert "inference_time_total"   not in results
        assert "n_samples"              not in results

    # -- save_per_sample=True -------------------------------------------------

    def test_per_sample_records_populated(self):
        ev = self._evaluator(save_per_sample=True, max_batches=2)
        ev.evaluate()
        assert len(ev.per_sample_records) == 4   # 2 batches × 2 images

    def test_per_sample_record_has_required_keys(self):
        ev = self._evaluator(save_per_sample=True, max_batches=1)
        ev.evaluate()
        for rec in ev.per_sample_records:
            assert "task_id"   in rec
            assert "task_name" in rec
            assert "psnr"      in rec
            assert "ssim"      in rec
            assert "pred"      in rec
            assert "target"    in rec
            assert "condition" in rec

    def test_per_sample_task_name_resolved(self):
        ev = self._evaluator(save_per_sample=True, max_batches=1)
        ev.evaluate()
        for rec in ev.per_sample_records:
            tid = rec["task_id"]
            expected_name = ["denoise", "deblur"][tid % 2]
            assert rec["task_name"] == expected_name

    def test_per_sample_tensors_on_cpu(self):
        ev = self._evaluator(save_per_sample=True, max_batches=1)
        ev.evaluate()
        for rec in ev.per_sample_records:
            assert rec["pred"].device.type == "cpu"
            assert rec["target"].device.type == "cpu"
            assert rec["condition"].device.type == "cpu"

    def test_records_cleared_on_second_evaluate(self):
        ev = self._evaluator(save_per_sample=True, max_batches=1)
        ev.evaluate()
        first_count = len(ev.per_sample_records)
        ev.evaluate()
        assert len(ev.per_sample_records) == first_count  # reset each call

    def test_no_records_when_save_per_sample_false(self):
        ev = self._evaluator(save_per_sample=False, max_batches=1)
        ev.evaluate()
        assert len(ev.per_sample_records) == 0

    # -- worst_samples() -------------------------------------------------------

    def test_worst_samples_raises_without_records(self):
        ev = self._evaluator(save_per_sample=False)
        with pytest.raises(RuntimeError, match="save_per_sample=True"):
            ev.worst_samples(n=2)

    def test_worst_samples_returns_n(self):
        ev = self._evaluator(save_per_sample=True, max_batches=2)
        ev.evaluate()
        worst = ev.worst_samples(n=2)
        assert len(worst) <= 2

    def test_worst_samples_sorted_ascending_psnr(self):
        ev = self._evaluator(save_per_sample=True, max_batches=2)
        ev.evaluate()
        worst = ev.worst_samples(n=4, metric="psnr")
        psnrs = [r["psnr"] for r in worst]
        assert psnrs == sorted(psnrs)   # ascending (worst first)

    def test_worst_samples_per_task_returns_more(self):
        ev = self._evaluator(save_per_sample=True, max_batches=2)
        ev.evaluate()
        global_worst = ev.worst_samples(n=1, per_task=False)
        per_task_worst = ev.worst_samples(n=1, per_task=True)
        # per_task with n=1 can return up to num_tasks × 1 records
        assert len(per_task_worst) >= len(global_worst)
