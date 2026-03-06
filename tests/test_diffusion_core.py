"""
tests/test_diffusion_core.py
=============================
Unit tests for the diffusion core: NoiseSchedule, GaussianDiffusion,
DDPMSampler, DDIMSampler.

Run::

    conda activate aip_diffusion
    cd TaskCondDiff
    pytest tests/test_diffusion_core.py -v
"""

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from taskcond_diffusion.diffusion import (
    DDIMSampler,
    DDPMSampler,
    GaussianDiffusion,
    NoiseSchedule,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────


def make_schedule(schedule: str = "cosine", timesteps: int = 100) -> NoiseSchedule:
    """Build a lightweight NoiseSchedule for testing (T=100)."""
    cfg = OmegaConf.create(
        {"schedule": schedule, "timesteps": timesteps, "cosine_s": 8e-3}
    )
    return NoiseSchedule(cfg)


def make_diffusion(
    schedule: NoiseSchedule,
    prediction_type: str = "epsilon",
) -> GaussianDiffusion:
    """Build a GaussianDiffusion from a schedule."""
    cfg = OmegaConf.create(
        {
            "prediction_type": prediction_type,
            "loss_type": "mse",
            "clip_denoised": True,
            "model_var_type": "fixed_small",
        }
    )
    return GaussianDiffusion(schedule, cfg)


class TinyUNet(nn.Module):
    """Minimal 2-layer UNet stub for testing, ignoring all conditioning."""

    def __init__(self, in_channels: int = 6, out_channels: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, out_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.net(x)


class ZeroUNet(nn.Module):
    """UNet stub that always outputs zeros.

    Used for determinism tests: with zero noise predictions the DDIM
    trajectory depends solely on the schedule and initial x_T, making
    two identical seeds provably identical.  Works with any channel count.
    """

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        task_id: torch.Tensor | None = None,
        text_embed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # When condition is stacked: input has 2*C channels; output C channels.
        out_ch = x.shape[1] // 2 if x.shape[1] % 2 == 0 else x.shape[1]
        return torch.zeros(
            x.shape[0], out_ch, x.shape[2], x.shape[3],
            device=x.device, dtype=x.dtype,
        )


# ─── Tests: NoiseSchedule ─────────────────────────────────────────────────────


class TestNoiseSchedule:
    @pytest.mark.parametrize("schedule", ["linear", "cosine", "sqrt"])
    def test_betas_range(self, schedule: str) -> None:
        """Beta values must lie strictly in (0, 1)."""
        sched = make_schedule(schedule)
        assert sched.betas.min() > 0.0
        assert sched.betas.max() < 1.0

    @pytest.mark.parametrize("schedule", ["linear", "cosine", "sqrt"])
    def test_alphas_cumprod_monotone(self, schedule: str) -> None:
        """ᾱ_t must be strictly decreasing (more noise at higher t)."""
        sched = make_schedule(schedule)
        diffs = sched.alphas_cumprod[1:] - sched.alphas_cumprod[:-1]
        assert (diffs < 0).all(), "alphas_cumprod must be monotonically decreasing"

    def test_q_sample_shape(self) -> None:
        """q_sample output shape must equal input shape."""
        sched = make_schedule()
        x = torch.randn(4, 3, 32, 32)
        t = torch.randint(0, 100, (4,))
        x_t = sched.q_sample(x, t)
        assert x_t.shape == x.shape

    def test_q_sample_zero_noise_at_t0(self) -> None:
        """At t=0 with β_0≈0, x_t should be close to x_0."""
        sched = make_schedule("cosine", timesteps=100)
        x = torch.randn(2, 3, 16, 16)
        t = torch.zeros(2, dtype=torch.long)
        noise = torch.zeros_like(x)
        x_t = sched.q_sample(x, t, noise=noise)
        assert torch.allclose(x_t, sched.sqrt_alphas_cumprod[0] * x, atol=1e-5)

    def test_schedule_to_device(self) -> None:
        """NoiseSchedule.to() must move all tensors without error."""
        sched = make_schedule()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sched.to(device)
        assert sched.betas.device.type == device.split(":")[0]

    def test_repr(self) -> None:
        sched = make_schedule()
        r = repr(sched)
        assert "NoiseSchedule" in r
        assert "timesteps=100" in r


# ─── Tests: GaussianDiffusion ────────────────────────────────────────────────


class TestGaussianDiffusion:
    @pytest.mark.parametrize(
        "prediction_type", ["epsilon", "x_start", "v"]
    )
    def test_training_losses_keys(self, prediction_type: str) -> None:
        """training_losses must return correct keys."""
        sched = make_schedule()
        diff = make_diffusion(sched, prediction_type)
        model = TinyUNet(in_channels=6, out_channels=3)
        x = torch.randn(2, 3, 16, 16)
        t = torch.randint(0, 100, (2,))
        cond = torch.randn(2, 3, 16, 16)
        out = diff.training_losses(model, x, t, condition=cond)
        for key in ("loss", "loss_per_sample", "noise", "x_t", "pred"):
            assert key in out, f"Missing key '{key}' in training_losses output"

    def test_training_loss_shape(self) -> None:
        """Loss must be scalar; loss_per_sample must be shape (B,)."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet()
        x = torch.randn(4, 3, 16, 16)
        t = torch.randint(0, 100, (4,))
        cond = torch.randn(4, 3, 16, 16)
        out = diff.training_losses(model, x, t, condition=cond)
        assert out["loss"].shape == torch.Size([])
        assert out["loss_per_sample"].shape == torch.Size([4])

    def test_training_loss_positive(self) -> None:
        """MSE loss must be non-negative."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet()
        x = torch.randn(2, 3, 16, 16)
        t = torch.randint(0, 100, (2,))
        cond = torch.randn(2, 3, 16, 16)
        out = diff.training_losses(model, x, t, condition=cond)
        assert out["loss"].item() >= 0.0

    def test_training_loss_backward(self) -> None:
        """Loss must support backprop."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet()
        x = torch.randn(2, 3, 16, 16)
        t = torch.randint(0, 100, (2,))
        cond = torch.randn(2, 3, 16, 16)
        out = diff.training_losses(model, x, t, condition=cond)
        out["loss"].backward()  # must not raise

    def test_p_mean_variance_shape(self) -> None:
        """p_mean_variance must return same spatial shape as x_t."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet()
        x_t = torch.randn(2, 3, 16, 16)
        t = torch.randint(0, 100, (2,))
        cond = torch.randn(2, 3, 16, 16)
        out = diff.p_mean_variance(model, x_t, t, condition=cond)
        assert out["mean"].shape == x_t.shape
        assert out["pred_x_start"].shape == x_t.shape

    def test_clip_denoised(self) -> None:
        """With clip_denoised=True, pred_x_start must be in [-1, 1]."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet()
        x_t = torch.randn(2, 3, 16, 16) * 5  # amplified input
        t = torch.randint(0, 100, (2,))
        cond = torch.randn(2, 3, 16, 16) * 5
        out = diff.p_mean_variance(model, x_t, t, condition=cond)
        assert out["pred_x_start"].min() >= -1.0 - 1e-5
        assert out["pred_x_start"].max() <= 1.0 + 1e-5

    def test_repr(self) -> None:
        sched = make_schedule()
        diff = make_diffusion(sched)
        r = repr(diff)
        assert "GaussianDiffusion" in r
        assert "epsilon" in r


# ─── Tests: DDIMSampler ───────────────────────────────────────────────────────


class TestDDIMSampler:
    def test_sample_shape(self) -> None:
        """DDIMSampler.sample must return correct output shape."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet()
        cfg = OmegaConf.create(
            {"sampling_timesteps": 10, "ddim_eta": 0.0, "ddim_discretize": "uniform"}
        )
        sampler = DDIMSampler(diff, cfg)
        shape = (2, 3, 16, 16)
        cond = torch.randn(*shape)
        x0 = sampler.sample(model, shape, condition=cond, device="cpu")
        assert x0.shape == torch.Size(shape)

    def test_deterministic_with_eta0(self) -> None:
        """With η=0 and same seed, two DDIM runs must produce identical outputs."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = ZeroUNet()  # deterministic zero-output -> no random drift
        cfg = OmegaConf.create(
            {"sampling_timesteps": 5, "ddim_eta": 0.0, "ddim_discretize": "uniform"}
        )
        sampler = DDIMSampler(diff, cfg)
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)
        torch.manual_seed(42)
        x0_a = sampler.sample(model, shape, condition=cond, device="cpu")
        torch.manual_seed(42)
        x0_b = sampler.sample(model, shape, condition=cond, device="cpu")
        assert not x0_a.isnan().any(), "DDIM output must not be NaN"
        assert torch.allclose(x0_a, x0_b, atol=1e-5)

    @pytest.mark.parametrize("discretize", ["uniform", "quad"])
    def test_discretize_strategies(self, discretize: str) -> None:
        """Both timestep-spacing strategies must complete without error."""
        sched = make_schedule()
        diff = make_diffusion(sched)
        model = TinyUNet(in_channels=6, out_channels=3)
        cfg = OmegaConf.create(
            {
                "sampling_timesteps": 5,
                "ddim_eta": 0.0,
                "ddim_discretize": discretize,
            }
        )
        sampler = DDIMSampler(diff, cfg)
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)  # always pass condition to match 6-ch model
        x0 = sampler.sample(model, shape, condition=cond, device="cpu")
        assert x0.shape == (1, 3, 8, 8)

    def test_repr(self) -> None:
        sched = make_schedule()
        diff = make_diffusion(sched)
        cfg = OmegaConf.create(
            {"sampling_timesteps": 50, "ddim_eta": 0.0, "ddim_discretize": "uniform"}
        )
        sampler = DDIMSampler(diff, cfg)
        r = repr(sampler)
        assert "DDIMSampler" in r
        assert "sampling_timesteps=50" in r


# ─── Tests: DDPMSampler ───────────────────────────────────────────────────────


class TestDDPMSampler:
    def test_sample_shape(self) -> None:
        """DDPMSampler.sample must return correct output shape."""
        sched = make_schedule(timesteps=10)
        diff = make_diffusion(sched)
        model = TinyUNet()
        cfg = OmegaConf.create({})
        sampler = DDPMSampler(diff, cfg)
        shape = (2, 3, 16, 16)
        cond = torch.randn(*shape)
        x0 = sampler.sample(model, shape, condition=cond, device="cpu")
        assert x0.shape == torch.Size(shape)
